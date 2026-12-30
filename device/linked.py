# PawTrace · 仅供授权评审，未经书面授权禁止商用 · PT-2a23c53e95d7e231
"""Per-frame matching on the CAM. Only the image window goes to the selected model."""

import json
import queue
import secrets
import threading
import time
import zipfile
from collections import deque
from types import SimpleNamespace

import edge
from journal import FINISHED, still
from tracking import BoxTracks


def packet(samples):
    nonce = secrets.token_hex(16)
    ages = [round((samples[-1][0] - stamp) * 1000) for stamp, _ in samples]
    header = json.dumps({"nonce": nonce, "ages_ms": ages}).encode()
    return nonce, header + b"\n" + b"".join(len(jpg).to_bytes(4, "big") + jpg for _, jpg in samples)


def decode(jpg):
    import cv2
    import numpy as np

    frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape != (480, 640, 3):
        raise ValueError("观察画面尺寸异常")
    return frame


def prediction(reply, nonce, stamp):
    from petbot_edge.runners.gemini_live import decode_result

    if reply["nonce"] != nonce:
        raise ValueError("观察结果已过期")
    return decode_result(
        {"data": reply["data"], "frame_width": 640, "frame_height": 480},
        (stamp, 640, 480, 640, 480),
        provider="MiniCPM",
        source=reply["model"],
    )


class Observation:
    """All tracks, tentative names and events belong to a single manual session."""

    def __init__(self, folder, rows, align_faces, closed, records, *, zone=None, retain=False):
        from petbot_edge.behavior_events import BehaviorEvents

        self.records = records
        self.records.begin()
        self.zone, self.retain = zone, retain
        self.support = {}
        self.verified = {}
        self.events = BehaviorEvents(review_required=False)
        self.profiles = {(r["species"], r["name"]): r for r in rows if r.get("local")}
        self.names = {key: r.get("alias", r["name"]) for key, r in self.profiles.items()}
        self.associator = None
        self.hints = {}
        self.crops = {}
        self.matches = {}
        self.stamp = None
        self.closed = closed
        self.warming = False
        if self.profiles:
            from petbot_edge.runners.pet_identity_fusion import PetIdentityAssociator

            env = edge.environment(folder, align_faces=align_faces)
            env.backends[edge.KEYS["cat"]]["stop_requested"] = closed.is_set
            cfg = {sp: env.backends[edge.KEYS[sp]] for sp, _ in self.profiles}
            self.associator = PetIdentityAssociator(cfg.get("cat"), "cpu", dog_config=cfg.get("dog"))

    def close(self):
        self.events.reset("interrupted")
        self.collect()
        if self.associator:
            self.associator.close()

    @staticmethod
    def context(samples, frame):
        from petbot_edge.runners.gemini_live import _same_scene

        stamp = samples[-1][0]
        current = edge.signature(frame)
        selected = [samples[-1]]
        for t, jpg in reversed(samples[:-1]):
            if stamp - t > 6 or not _same_scene(edge.signature(decode(jpg)), current):
                break
            selected.append((t, jpg))
        return current, selected[::-1]

    def empty(self, stamp):
        self.support.clear()
        self.stamp = stamp
        self.warming = False
        self.hints.clear()
        self.crops.clear()
        self.matches.clear()
        if self.associator:
            self.associator.observe_empty(stamp, 640, 480)
        self.events.tick(stamp)
        self.collect()

    def identify(self, frame, stamp, species):
        self.warming = False
        self.hints.clear()
        self.crops.clear()
        self.matches.clear()
        self.stamp = stamp
        if not self.associator:
            return
        self.associator.observe_frame(frame, stamp, species=species)
        for sp in self.associator.supported_species:
            history = self.associator._snapshots[sp]
            if not history or history[-1][0] != stamp:
                continue
            for item in history[-1][3]:
                self.crops[(sp, item["tracker_id"])] = item["bbox_xyxy"]
                self.matches[(sp, item["tracker_id"])] = item["identity"]
            subjects = [
                SimpleNamespace(track_id=x["tracker_id"], actions={"identity": x["identity"]})
                for x in history[-1][3]
            ]
            if sp == "cat":
                self.warming = edge.needs_neighbors(self.associator._runners[sp], subjects) or any(
                    s.actions["identity"].get("branch") in ("face_only", "body_only") for s in subjects
                )
            self.hints[sp] = edge._identity_hints(subjects, sp, self.names)

    def profile(self, sp, info):
        if not info.get("matched") or info.get("backfilled") or info.get("group") != edge.GROUP:
            return None
        return self.profiles.get((sp, info["name"]))

    def neighbors(self, item):
        # Dog history resets after a three-second gap. Reuse a real adjacent frame from
        # this window, never a score from a different scene or from the live overlay.
        prior = self._cat_neighbors(item)
        has_dog = "dog" in item.species and any(sp == "dog" for sp, _ in self.profiles)
        need_dog = has_dog and (self.stamp is None or item.stamp - self.stamp > 3
                               or not any(sp == "dog" for sp, _ in self.matches))
        if (need_dog and not prior and len(item.samples) > 1
                and (self.stamp is None or item.samples[-2][0] > self.stamp)):
            prior = item.samples[-2:-1]
        return [(stamp, jpg, item.species if need_dog and stamp == prior[-1][0] else {"cat"})
                for stamp, jpg in prior]

    def _cat_neighbors(self, item):
        if not self.warming or "cat" not in item.species or self.stamp is None:
            return []
        prior = [(t, j) for t, j in item.samples[-3:-1] if t > self.stamp]
        cats = [info for (sp, _), info in self.matches.items() if sp == "cat"]
        # A delayed dual confirmation cannot bridge a gap in V2. Recheck the latest
        # frame first instead of spending two encoder passes on a disconnected history.
        if (
            prior
            and prior[0][0] - self.stamp > 1.5
            and len(cats) == 1
            and cats[0].get("evidence") == "direct"
            and cats[0].get("branch") == "dual"
        ):
            return []
        return prior

    def checks(self, frame, stamp, species, cards):
        """Keep the decision for this particular crop even if the live scene has moved on."""
        by_track = {
            (c["species"], c["identity_track"]): c for c in cards if c["identity_track"] is not None
        }
        results = []
        for (sp, track), info in self.matches.items():
            if sp not in species:
                continue
            row = self.profile(sp, info)
            linked = by_track.get((sp, track))
            results.append(
                dict(
                    stamp=stamp,
                    species=sp,
                    name=row.get("alias", row["name"]) if row else None,
                    identity_evidence=info.get("evidence") if row else None,
                    hint=self.hints.get(sp, {}).get(track) if not row else None,
                    reason=info.get("reason"),
                    score=float(info.get("score") or 0),
                    threshold=float(info.get("threshold") or 0),
                    branch=info.get("branch"),
                    light=info.get("light"),
                    count=int(info.get("observation_count") or 0),
                    thumb=edge._thumbnail(frame, self.crops[(sp, track)]),
                    linked=bool(linked and row and linked["profile_id"] == row["id"]),
                    aligned=linked is not None,
                )
            )
        for sp in sorted(species):
            if not any(c["species"] == sp for c in results):
                supported = any(k[0] == sp for k in self.profiles)
                results.append(
                    dict(
                        stamp=stamp,
                        species=sp,
                        name=None,
                        hint=None,
                        thumb=None,
                        reason="no_detection" if supported else "species_unsupported",
                        aligned=False,
                        linked=False,
                    )
                )
        return results

    def remember_support(self, frame, result):
        """A display trail never supplies evidence. Count only attributed samples of this action."""
        now = result.timestamp
        previous, self.support = self.support, {}
        for s in result.subjects:
            info = s.actions.get("identity") or {}
            row = self.profile(s.category, info)
            if not row or info.get("evidence") == "track":
                continue
            action = s.actions["behavior"]
            run = previous.get(s.track_id)
            if (not run or run["row"]["id"] != row["id"] or run["label"] != action["label"]
                    or not 0 < now - run["last"] <= self.events.missing_seconds):
                run = dict(row=row, first=now, count=0, label=action["label"], pictures=[])
            run.update(last=now, count=run["count"] + 1, evidence=action["evidence"])
            if self.retain:
                pic = still(frame, s.bbox_xyxy)
                if pic:
                    run["pictures"] = run["pictures"][:2] + [pic]
            self.support[s.track_id] = run

    def collect(self, stamp=None):
        for event in self.events.drain():
            if not self.profiles:
                continue
            key = event["id"]
            identity = event.get("identity") or {}
            row = self.profile(event["subject"]["category"], identity)
            final = event["status"] in FINISHED
            run = self.support.get(event["track_id"])
            best = self.verified.get(key)
            if (identity.get("reason") == "identity_conflict"
                    or (best and row and row["id"] != best["row"]["id"])):
                self.verified[key] = best = False
                row = None
            elif (best is not False and row and run and run["row"]["id"] == row["id"]
                  and run["label"] == event["behavior"] and run["last"] == stamp
                  and run["first"] >= event["start"]
                  and (event["behavior"] == "jumping" or
                       (run["count"] >= 3 and run["last"] - run["first"] >= self.events.confirmation_seconds))
                  and (not best or run["last"] - run["first"] >= best["last"] - best["first"])):
                self.verified[key] = best = dict(run, pictures=list(run["pictures"]))
            if best and best["last"] <= event["end"]:
                row = best["row"]
                event = dict(event, start=best["first"], end=best["last"],
                             partial=best["last"] < event["end"] or best["first"] > event["start"],
                             evidence=best["evidence"], observation_count=best["count"])
            elif event["behavior"] in ("eating", "drinking") or best is False:
                row = None
            self.records.update(event, row, self.zone, best["pictures"] if self.retain and best else None)
            if final:
                self.verified.pop(key, None)

    def combine(self, frame, result, start):
        if result.timestamp != self.stamp or self.closed.is_set():
            return []
        if self.associator:
            result = self.associator.enrich_prediction(result)
            for subject in result.subjects:
                info = subject.actions["identity"]
                if info.get("matched") and not self.profile(subject.category, info):
                    info.update(matched=False, name=None, pet_id=None, reason="unmatched")
        self.events.observe(result, start)
        self.remember_support(frame, result)
        self.collect(result.timestamp)
        return self.cards(frame, result)

    def cards(self, frame, result, *, pending=False):
        from petbot_edge.runners.gemini_live import (
            BEHAVIOR_LABELS,
            EMOTION_LABELS,
            emotion_display_text,
        )

        cards = []
        for index, subject in enumerate(sorted(result.subjects, key=lambda s: s.bbox_xyxy[0]), 1):
            sp, actions = subject.category, subject.actions
            info = {} if pending else actions.get("identity") or {}
            row = self.profile(sp, info)
            track = info.get("tracker_id")
            raw = self.matches.get((sp, track)) if track is not None and not pending else None
            reason = info.get("reason")
            if (
                not pending
                and self.associator
                and track is None
                and reason in ("no_gallery", "unmatched")
            ):
                reason = "position" if any(k[0] == sp for k in self.crops) else "no_detection"
            behavior, emotion = actions["behavior"], actions["emotion"]
            event = behavior.get("event") or {
                "status": "candidate",
                "duration_seconds": 0,
                "label": "unknown",
            }
            crop = self.crops.get((sp, track), subject.bbox_xyxy) if not pending else subject.bbox_xyxy
            cards.append(
                dict(
                    species=sp,
                    track=subject.track_id or index,
                    box=subject.bbox_xyxy,
                    identity_track=track,
                    position=index,
                    reason=reason,
                    score=raw.get("score") if raw else None,
                    threshold=raw.get("threshold") if raw else None,
                    pending=pending,
                    name=row.get("alias", row["name"]) if row else None,
                    identity_evidence=info.get("evidence") if row else None,
                    profile_id=row["id"] if row else None,
                    hint=self.hints.get(sp, {}).get(track)
                    if not row and info.get("reason") == "below_threshold"
                    else None,
                    behavior=BEHAVIOR_LABELS[behavior["label"]],
                    evidence=behavior["evidence"],
                    emotion=EMOTION_LABELS[emotion["label"]],
                    detail=emotion_display_text(emotion, sp),
                    mood_evidence=emotion["evidence"],
                    thumb=edge._thumbnail(frame, crop),
                    event=BEHAVIOR_LABELS.get(event["label"]),
                    status=event["status"],
                    duration=event["duration_seconds"],
                    stamp=result.timestamp,
                )
            )
        return cards


def normalize_mac_boxes(result, boxes):
    """Some 1B responses put every box in x,y order. Require full multi-target agreement."""
    from petbot_edge.runners.animal_detect import box_iou
    from petbot_edge.runners.pet_identity_fusion import _MIN_MATCH_IOU

    if len(result.subjects) < 2 or len(boxes) != len(result.subjects):
        return
    alternatives = {}
    for subject in result.subjects:
        a, b, c, d = subject.bbox_xyxy
        flipped = [b * 640 / 480, a * 480 / 640, d * 640 / 480, c * 480 / 640]
        same = [(i, box) for i, (sp, box) in enumerate(boxes) if sp == subject.category]
        if any(box_iou(subject.bbox_xyxy, box) >= _MIN_MATCH_IOU for _, box in same):
            return
        matches = [i for i, box in same if box_iou(flipped, box) >= 0.5]
        if len(matches) != 1 or matches[0] in alternatives:
            return
        alternatives[matches[0]] = (subject, flipped)
    for subject, box in alternatives.values():
        subject.bbox_xyxy = box


class LinkedObserver(threading.Thread):
    """Independent local detection, one-Hz model samples and one request in flight."""

    def __init__(self, folder, rows, align_faces, client, records, *, zone=None, retain=False):
        super().__init__(name="pet-observation", daemon=True)
        self.folder, self.rows, self.align_faces = folder, rows, align_faces
        self.client, self.records = client, records
        self.zone, self.retain = zone, retain
        self.closed = threading.Event()
        self.ready = threading.Condition()
        self.slot = None
        self.tracks = None
        self.queue = deque(maxlen=4)
        self.timeline = queue.Queue(maxsize=24)
        self.preview = (0, [])
        self.checks = ()
        self.resolved = {}
        self.epoch = 0
        self.next_at = 0
        self.status = "正在准备宠物观察"
        self.result = (0, [])
        self.sent = self.sent_bytes = 0
        self.error = False
        self.start()

    def stop(self):
        self.closed.set()
        with self.ready:
            self.slot = None
            self.queue.clear()
            self.ready.notify_all()
        self.result = (0, [])
        self.preview = (0, [])
        self.checks = ()
        self.resolved = {}

    def publish(self, frame):
        now = time.monotonic()
        if self.closed.is_set() or now < self.next_at:
            return
        self.next_at = now + (0.24 if self.rows else 1)
        jpg = edge.sample_jpeg(frame, self.zone)
        if not 4 <= len(jpg) <= 512 * 1024:
            raise ValueError("帧大小异常")
        with self.ready:
            if not self.closed.is_set():
                self.slot = (now, jpg)
                self.ready.notify()

    def display(self, now):
        """Newest window wins. Only an uninterrupted track can carry a display hint."""
        with self.ready:
            batches = [
                cards for epoch, cards in (self.result, self.preview)
                if epoch == self.epoch and cards and 0 <= now - cards[0]["stamp"] <= 12
            ]
            cards = max(batches, key=lambda batch: batch[0]["stamp"], default=[])
            if cards and cards[0]["pending"]:
                cards = [dict(c, following=self.tracks.following(c, now) if self.tracks else None)
                         for c in cards]
            return self.epoch, cards

    def take(self):
        with self.ready:
            self.ready.wait_for(lambda: self.closed.is_set() or self.slot is not None)
            if self.closed.is_set():
                return None
            item, self.slot = self.slot, None
            return item

    def enqueue(self, item):
        while not self.closed.is_set():
            try:
                self.timeline.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def identify(self, obs, frame, stamp, species):
        obs.identify(frame, stamp, species)
        if self.tracks and not self.closed.is_set():
            decisions = []
            for key, info in obs.matches.items():
                row = obs.profile(key[0], info)
                name = row.get("alias", row["name"]) if row else None
                decisions.append((key[0], obs.crops[key], name, info.get("evidence")))
            self.tracks.identify(stamp, species, decisions)

    def remember(self, obs, frame, stamp, species, cards):
        if not self.rows or self.closed.is_set():
            return
        checks = obs.checks(frame, stamp, species, cards)
        # Reader invalidation affects live overlays, never the decision on a completed sample.
        self.checks = (tuple(checks) + self.checks)[:16]
        for c in checks:
            state = (
                (c.get("identity_evidence") or "confirmed")
                if c["name"]
                else c["reason"] or "unconfirmed"
            )
            print(
                "Local match",
                c["species"],
                state,
                c.get("branch", "-"),
                "frames",
                c.get("count", 0),
                "associated",
                c["linked"],
                "age",
                round(time.monotonic() - stamp, 1),
                flush=True,
            )

    def resolve(self, item, cards):
        if not self.rows or self.closed.is_set():
            return
        # The pending detail page may still be open after the live timeline has moved on.
        # An empty batch means this sample was skipped, not that a neighboring match applies.
        recent = self.resolved.copy()
        recent[item.stamp] = cards
        if len(recent) > 12:
            recent.pop(next(iter(recent)))
        self.resolved = recent

    def process(self, obs):
        """Keep the observation timeline ordered while slower CAM identity work runs separately."""
        while not self.closed.is_set():
            try:
                item = self.timeline.get(timeout=0.2)
            except queue.Empty:
                continue
            if item.scene_changed:
                obs.events.reset("source_changed")
                obs.collect()
                obs.support.clear()
                if obs.associator:
                    obs.associator.reset()
                obs.warming = False
            if not item.samples:
                obs.empty(item.stamp)
                continue
            # Always feed every behavior result to the event engine. Run the expensive
            # identity encoder only on the most recent window, never reuse its name.
            current = self.timeline.empty() and item.epoch == self.epoch
            if current:
                frame = decode(item.samples[-1][1])
                for stamp, jpg, species in obs.neighbors(item):
                    if self.closed.is_set():
                        return
                    prior = decode(jpg)
                    self.identify(obs, prior, stamp, species)
                    if any(v.get("matched") for v in obs.matches.values()):
                        self.remember(obs, prior, stamp, species, [])
                if self.closed.is_set():
                    return
                self.identify(obs, frame, item.stamp, item.species)
            while not item.done.wait(0.1):
                if self.closed.is_set():
                    return
            if self.closed.is_set():
                return
            if item.result is None or not item.result.subjects:
                if current:
                    self.remember(obs, frame, item.stamp, item.species, [])
                self.resolve(item, [])
                obs.empty(item.stamp)
            elif current:
                cards = obs.combine(frame, item.result, item.samples[0][0])
                if self.tracks:
                    self.tracks.attach(cards)
                self.remember(obs, frame, item.stamp, item.species, cards)
                self.resolve(item, cards)
                with self.ready:
                    if cards and item.epoch == self.epoch and not self.closed.is_set():
                        self.result = (item.epoch, cards)
            else:
                # No identity evidence on skipped samples. Never attach a neighboring snapshot.
                obs.events.observe(item.result, item.samples[0][0])
                obs.support.clear()
                obs.collect()
                self.resolve(item, [])

    def request(self, obs, item, frame, boxes):
        try:
            if self.closed.is_set() or item.epoch != self.epoch:
                return
            nonce, body = packet(item.samples)
            self.sent += len(item.samples)
            self.sent_bytes += sum(len(b) for _, b in item.samples)
            response = self.client.observe(body)
            if self.closed.is_set():
                return
            try:
                result = prediction(response, nonce, item.stamp)
            except (ValueError, TypeError, KeyError, AttributeError):
                self.clear("本次结果无效，等待下次观察", item)
                return
            if response["model"] == "minicpm-v-4.7-1b-q8_0":
                normalize_mac_boxes(result, boxes)
            if not result.subjects:
                self.clear("暂未确认画面中的猫狗", item)
            elif self.rows:
                cards = obs.cards(frame, result, pending=True)
                if self.tracks:
                    self.tracks.attach(cards)
                with self.ready:
                    if item.epoch == self.epoch and not self.closed.is_set():
                        self.preview = (item.epoch, cards)
            item.result = result
        except Exception as exc:
            if not self.closed.is_set():
                print("Observation request", type(exc).__name__, flush=True)
                self.fail("观察服务不可用，已停止发送")
        finally:
            item.done.set()

    def clear(self, status, item=None):
        with self.ready:
            if item is None or item.epoch == self.epoch:
                if item is not None and self.tracks:
                    self.tracks.interrupt(item.stamp)
                self.epoch += 1
                self.result = self.preview = (self.epoch, [])
                self.status = status
                self.queue.clear()

    def fail(self, status):
        self.status = status
        self.error = True
        self.stop()

    def watch(self, obs, gate, options):
        from petbot_edge.runners.gemini_live import _same_scene

        after = sample_at = 0
        previous = pending = None
        visible = False
        self.status = "等待猫狗出现"
        while sample := self.take():
            stamp, jpg = sample
            frame = decode(jpg)
            current = edge.signature(frame)
            found = gate.predict(frame, classes=[15, 16], **options)[0].boxes
            if self.tracks:
                changed, boxes = self.tracks.observe(frame, stamp, found, current)
            else:
                changed = previous is not None and not _same_scene(previous, current)
                boxes = [("cat" if int(o.cls) == 15 else "dog", o.xyxy[0].tolist()) for o in found]
            previous = current
            if changed or (visible and not boxes):
                self.clear("场景已变化" if changed else "等待猫狗出现")
                self.enqueue(SimpleNamespace(stamp=stamp, samples=[], scene_changed=changed))
            visible = bool(boxes)
            if stamp < sample_at:
                continue
            sample_at = stamp + 1
            if not visible:
                self.enqueue(SimpleNamespace(stamp=stamp, samples=[], scene_changed=False))
                continue
            with self.ready:
                self.queue.append(sample)
                samples = list(self.queue)
                epoch = self.epoch
            if stamp < after or (pending and not pending.is_set()):
                continue
            _, samples = obs.context(samples, frame)
            self.status = "正在分析身份、行为与情绪" if self.rows else "正在分析行为与情绪"
            pending = threading.Event()
            item = SimpleNamespace(
                scene_changed=False,
                samples=samples,
                stamp=stamp,
                species={sp for sp, _ in boxes},
                epoch=epoch,
                done=pending,
                result=None,
            )
            if not self.enqueue(item):
                return
            threading.Thread(
                target=self.request, args=(obs, item, frame, boxes), daemon=True, name="window-request"
            ).start()
            after = stamp + 2.9

    def follow(self, obs, gate, options):
        try:
            self.watch(obs, gate, options)
        except Exception as exc:
            if not self.closed.is_set():
                print("Observation", type(exc).__name__, flush=True)
                self.fail("采样失败，已停止发送")

    def run(self):
        with edge.LOCK:
            if self.closed.is_set():
                return
            obs = gate = None
            try:
                import cv2

                cv2.setNumThreads(1)
                pkg = edge.observation_runtime(self.folder)
                with zipfile.ZipFile(pkg) as archive:
                    options = json.loads(archive.read("petbot_edge/gate.json"))
                gate = edge.Detector(edge._detectors(pkg.parent)["pets"], "detect")
                if self.rows:
                    self.tracks = BoxTracks()
                obs = Observation(self.folder, self.rows, self.align_faces, self.closed, self.records,
                                  zone=self.zone, retain=self.retain)
                reader = threading.Thread(
                    target=self.follow, args=(obs, gate, options), daemon=True, name="pet-window"
                )
                reader.start()
                try:
                    self.process(obs)
                except Exception as exc:
                    if not self.closed.is_set():
                        print("Pet association", type(exc).__name__, flush=True)
                        self.fail("本机分析异常，已停止发送")
                finally:
                    self.stop()
                    reader.join()
            except Exception as exc:
                if not self.closed.is_set():
                    print("Pet observation", type(exc).__name__, flush=True)
                    self.status = "本机分析异常，已停止发送"
                    self.error = True
                    self.stop()
            finally:
                if obs:
                    obs.close()
                del obs, gate
                edge.release_memory()

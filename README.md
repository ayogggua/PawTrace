# PawTrace · 多宠观察员

![PawTrace 多宠观察员项目海报。晨光中进食的橘猫、追球的柯基和傍晚熟睡的虎斑猫。](assets/pawtrace.png)

**看见每一只的日常。** 早上哪只猫吃了早餐？午后谁在客厅追球？傍晚两只猫挤在沙发上，刚才一直在理毛的是哪一只？

PawTrace 在松果 CAM（MaixCAM2）上为猫狗分别建档，把画面里的动作和具体的宠物关联起来。打开一只宠物的档案，就能按时间查看它做了什么、持续多久，以及当时画面中的判断依据。

> **0.7.0 · 非商业评审版**　仅供获授权的接收方内部评审。未经著作权人事先书面授权，禁止商用、公开发布或转交第三方。详见 [许可声明](LICENSE)。

## 一次观察如何变成一条记录

1. **认出每一只。** 在设备上拍摄单只宠物的短视频，核对采集质量和相似档案后确认保存。建档和身份识别支持离线运行。
2. **观察当下的动作。** 手动开始联网观察后，MiniCPM-V 4.7 结合前后画面，逐只分析进食、饮水、玩耍、奔跑、理毛、休息等行为。放松、兴奋或不安等情绪推测会附上可见依据。
3. **把动作记到合适的档案。** 设备核对同一采样时刻的目标位置和身份。两只猫交叉或互相遮挡时，仅靠跟踪延续的名字不会成为事件归属依据。
4. **回看一段完整的活动。** 连续出现的同一动作会合并成事件。可查看起止时间和观察依据，启用本机留存后可回看关键帧。Mac 录像模式另支持视频片段回放。

| 运行方式 | 适用场景 | 数据流向 |
| --- | --- | --- |
| 本机检测 | 离线建档、识别猫狗身份 | 使用板端档案，画面留在设备 |
| 宠物观察 | 多宠同框，逐只查看行为和情绪 | 经确认向已配对的 Mac 或私有网关发送每组 1–4 帧，身份在板端关联 |
| 辅助建档 | 由配对服务协助提取猫的 V2 特征 | 单次授权后发送 6 或 10 张采样画面，昵称和原有档案留在设备，查重和保存由设备完成 |
| Mac 录像 | 需要按日期回看事件视频 | 连续传帧至配对的 Mac，使用 Mac 上独立的档案和录像 |

板端默认不持久保存事件关键帧。每次观察可单独开启留存，最多保留 7 天、192 条记录，每条至多 3 张关键帧。Mac 录像单独管理。

## 源码入口

| 关注点 | 代码 |
| --- | --- |
| 相机、触屏与本机模式 | [设备入口](device/main.py) · [推理设置](device/modes.py) · [界面](device/terminal.py) |
| 猫狗建档与识别 | [档案管理](device/profiles.py) · [建档质检](device/enrollment.py) · [离线识别](device/edge.py) |
| 多宠同框与事件归属 | [身份关联](device/linked.py) · [目标跟踪](device/tracking.py) · [本机事件](device/journal.py) |
| MiniCPM 与辅助建档 | [私有网关](gateway/relay.py) · [多帧观察](gateway/observation.py) · [特征提取](gateway/features.py) |
| Mac 观察与回放 | [局域网服务](gateway/mac.py) · [会话](gateway/session.py) · [事件查询](gateway/records.py) · [预览界面](preview/) |

## 部署说明

仓库包含应用层源码。**完整推理需要单独提供的视觉运行库、模型权重和观察模板。** 请在部署环境中填写下文的空白配置，真实配置保存在仓库外。使用相机时先部署板端，再按需要选择私有网关或 Mac。只需本地视频回放时，可直接阅读第 4 节。

### 1. 核验交付版本

在仓库根目录使用 Python 3.11 执行以下命令，无需模型或硬件。

```bash
python3.11 -B device/main.py --version
python3.11 -B -m gateway --version
python3.11 -B -m gateway --help
shasum -a 256 -c SHA256SUMS
```

两个入口应显示相同的交付编号 `PT-4A97420EE2B86897A6C2`。校验清单对应原始交付文件，修改源码后摘要会变化。Linux 可使用 `sha256sum -c SHA256SUMS`。

### 2. 松果 CAM 板端

准备支持 640 × 480 显示和触摸的 MaixCAM2、匹配的 MaixPy、Python 3.11、NumPy、OpenCV、Pillow、SciPy、ONNX Runtime 和中文字体。视频回放可用 PyAV 或 MaixPy 视频解码器。

1. 将 [应用清单](device/app.yaml) 列出的文件从 `device/` 复制到设备独立目录 `/maixapp/apps/pawtrace_review/`。如需出现在系统菜单中，按设备启动器的应用注册方式使用 ID `pawtrace_review` 和入口 `main.py`。
2. 将下表所列的已授权组件放在应用目录内。私有目录权限设为 `0700`，私有文件和配对文件设为 `0600`。使用空白档案开始评审。
3. 在设备端应用目录执行 `python3 -B main.py --standalone` 或从菜单启动。进入「档案」完成本机建档，再到「推理设置」选择「本机检测」并开启身份识别。

| 板端相对路径 | 另行提供的内容 |
| --- | --- |
| `private/vision.zip` | 与本版兼容的板端视觉运行库 |
| `private/v2/` | avito、petreid、ecpose 各自的 ONNX 图和外部数据文件，可选配套的快速查询图 |
| `private/npu/` | `active.json` 和 body、face、pets 三组匹配的检测模型、描述文件和标签 |

### 3. 私有网关与 MiniCPM

设备访问 HTTPS 网关，网关再调用已授权的 MiniCPM 服务。**模型令牌只留在网关上。** 从仓库根目录准备独立环境和配置目录。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r gateway/requirements-relay.txt
umask 077
CONF="$HOME/.config/pawtrace-review"
mkdir -p "$CONF"
chmod 700 "$CONF"
test -e "$CONF/device.token" || openssl rand -hex 32 > "$CONF/device.token"
```

在 `$CONF/private.toml` 中填写模型服务的 HTTPS 基础地址和上游令牌。地址应以 `/v1` 结尾，不含具体的对话路由。仅同机部署时可使用显式指定端口的 HTTP 回环地址。当前适配的模型标识见 [gateway/relay.py](gateway/relay.py)。

```toml
[minicpm]
endpoint = ""
token = ""
```

将与该模型匹配的逐宠观察模板 `observation.json` 放入同一目录。自由场景描述使用示例指令，正式的逐宠提示词和业务规则需随授权模板单独配置。设备令牌须与模型令牌不同。

以下命令用于直接启用 HTTPS。填入网关的监听地址、证书链和私钥文件路径后执行。使用同机 HTTPS 反向代理时，可改用默认回环监听并通过 `--ingress-host` 限定代理传入的域名。

```bash
GATEWAY_BIND=""
TLS_CERT=""
TLS_KEY=""
chmod 600 "$CONF/private.toml" "$CONF/device.token" "$CONF/observation.json"
.venv/bin/python -B -m gateway.relay \
  --config "$CONF/private.toml" --device-token "$CONF/device.token" \
  --host "${GATEWAY_BIND:?请填写监听地址}" --port 18883 \
  --cert "${TLS_CERT:?请填写证书路径}" --key "${TLS_KEY:?请填写私钥路径}"
```

在板端应用目录创建 `pairing.json`。其中 `url` 填设备可达的网关 HTTPS 根地址，包含所需端口，省略 `/v1` 和接口路径。`device_token` 填 `device.token` 中的值。使用私有 CA 时另放 `gateway.pem`。

```json
{
  "url": "",
  "device_token": ""
}
```

重启应用，在「私有服务器」中检查连接，再用获授权的画面验证「宠物观察」。配对成功只表示设备通过了网关鉴权。启用辅助建档还需通过 `--feature-root` 指定独立的 CPU 运行库与模型目录。

### 4. Mac 局域网服务与本地回放

准备已授权的视觉工程 Git 工作区及其 Python 3.11 环境，包括视觉配置、模型、提示词、PyTorch、TorchVision、cryptography 和 FFmpeg。将 `PINEA_LAB` 指向该工作区根目录。应用数据位于 `~/Library/Application Support/PawTrace-Review/`，与开发版隔离。

```bash
export PINEA_LAB=""
PY="${PINEA_LAB:?请填写视觉工程根目录}/.venv/bin/python"
"$PY" -B -m gateway --space review --device cpu doctor
```

- **局域网观察**　将获授权的 `llama-server` 放到应用数据目录的 `bin/llama-b13304/`，把 MiniCPM-V 4.7 1B 的两个文件放入 `models/`。文件名和摘要见 [模型适配器](gateway/inference.py)。运行 `"$PY" -B -m gateway.mac --interface en0`，将 `en0` 替换为实际私网接口。
- **板端配对**　将 Mac 应用数据目录下的 `spaces/mac/mac.pem` 安全复制到板端应用目录。按上一节的 JSON 格式另建 `mac.json`，填启动时显示的 HTTPS 地址（小写 `.local` 主机名、端口 18883、无末尾斜杠）及 `mac.token` 中的值。`mac.key` 只保留在 Mac 上。
- **本地视频回放**　使用以下命令登记获授权的本地视频并启动身份识别。按终端提示打开本机预览页。此模式不调用远程 MiniCPM。

```bash
VIDEO=""
CREDIT=""
"$PY" -B -m gateway --space review add sample "${VIDEO:?请填写视频路径}" \
  --credit "${CREDIT:?请填写素材来源和授权范围}"
"$PY" -B -m gateway --space review --device cpu serve sample --mode identity
```

Mac 自检应正常退出，并显示三个视觉组件加载完成、两项观察模板已加载。空白档案的样本数为 0。若在 Apple Silicon 上遇到 ONNX Runtime 1.29.0 退出时的 `recursive_mutex` 异常，可在隔离环境中复核 1.23.2。

## 验收范围

本版使用独立环境验证了 CPU 自检、本地合成视频回放和网关 HTTPS 配对。海报为场景插画。实机识别表现、行为与情绪分析效果需在获授权的设备、模型和真实样本上另行验证。

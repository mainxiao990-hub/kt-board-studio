# KT Board Studio · 新款式自动化上新标准作业程序（AUTO_ADD_SKU_SOP）

> 适用范围：`FORM & MOOD · 形绪视觉` 本地隔离工程（`D:\Projects\kt-board-studio\`），适用于后续由参考图或原料图快速上新 `YS-05`、`YS-06` 等所有新款式。

---

## 一、红线规范与方式 A 安全边界（严禁突破）

1. **交付防泄漏边界**：最终打包进 `sets/<SKU>/05_delivery_zip/*.zip` 的压缩包内，**只允许**包含白名单内的：
   - `01_print_files/`：展平无 Alpha 的 100 DPI 印刷成品三格式（`TIFF LZW` / `JPG q=95` / `PNG`）
   - `02_cutlines/`：纯矢量 1:1 闭合刀线（`PDF` + `SVG`，`#FF00FF`，`0.25pt`，0 位图，0 文字，兼容 CDR）
   - 印前交付说明单（`PDF` + `TXT`）
   - **严禁混入**：`00_raw_ingest/`、`01_ref/`、`02_master/`、`qa_visual/`、`04_showcase_xhs/`（含 `scene_mockups/`）、`config/`、`assets/fonts/`、`assets/scenes/`、客户未裁切原图。
2. **免费商用字体合规**：
   - 仅允许使用 `assets/fonts/` 中已验证协议（SIL OFL 1.1 / Apache 2.0）的开源字体，且每款字体必须在 `assets/fonts/` 同级留存独立命名的许可协议文件（如 `<FontName>_OFL_LICENSE.txt`）。
   - **严禁**调用 Windows 系统商业字体（如微软雅黑、方正、黑体、苹方等）用于最终印刷母版或动态改字渲染。
   - 当前已入库开源商用字体库（全部留档 `*_OFL_LICENSE.txt`）：
     - `ResourceHanRoundedCN-Bold.ttf`（资源圆体 Bold，SIL OFL 1.1 — 通用中文圆体 / 品牌 UI 与水印默认字体）
     - `MaShanZheng-Regular.ttf`（马善政毛笔楷书，SIL OFL 1.1 — 豪放手写大字）
     - `ZCOOLKuaiLe-Regular.ttf`（站酷快乐体，SIL OFL 1.1 — 活泼卡通中文标题）
     - `NotoSerifSC-Bold.ttf`（思源宋体 Variable，SIL OFL 1.1 — 法式/复古/轻奢杂志中文）
     - `NotoSansSC-Bold.ttf`（思源黑体 Variable，SIL OFL 1.1 — 极简现代高质感中文）
     - `DynaPuff-Bold.ttf`（DynaPuff，SIL OFL 1.1 — 粗胖弹跳卡通英文）
     - `LilitaOne-Regular.ttf`（Lilita One，SIL OFL 1.1 — 复古粗体英文副标）
     - `Pacifico-Regular.ttf`（Pacifico，SIL OFL 1.1 — 花体英文装饰）
     - `PlayfairDisplay-Bold.ttf`（Playfair Display，SIL OFL 1.1 — 法式轻奢衬线英文）
     - `ArchivoBlack-Regular.ttf`（Archivo Black，SIL OFL 1.1 — 美式复古海报粗体英文）
3. **跨平台与版本库隔离**：
   - 所有目录/编号统一使用 ASCII 字母、数字与 `-` / `_`；脚本一律使用 `pathlib.Path` 与 `encoding="utf-8"`。
   - Git 仓库**仅追踪**纯文本代码、配置与文档（`scripts/`、`config/`、`docs/`、`SOP.md`、`README.md`、`.gitignore`）；所有 `sets/`、`menu_site/`、`assets/scenes/` 及大体积二进制素材均由 `.gitignore` 严格忽略。

---

## 二、新款式 3 种生产模式与选型矩阵

统一由 `scripts/common.py` 的 `get_sku_mode()` 识别：

| 模式 (`sku_mode`) | 适用场景 | 典型代表 | 日常接单命令示例 |
| :--- | :--- | :--- | :--- |
| `photo_custom` | 需填客户照片 + 动态改字（支持圆形 `shape: "circle"` 与矩形槽位、多板件多字段） | `YS-01`、`YS-03` | `python scripts/new_order.py --set YS-03 --order ORD_01 --age "5" --name "Mia's" --photos-dir "D:\photos" --run` |
| `text_custom` | **0 照片 + 1~N 个动态改字**（支持 `prefix`/`suffix` 如中括号 `[称呼]`、超长自动缩字防溢出） | `YS-04` | `python scripts/new_order.py --set YS-04 --order ORD_02 --recipient "陈小姐" --run` |
| `fixed_set` | 固定成品套装（0 照片 + 0 动态文字，拍下即发） | `YS-02` | `python scripts/new_order.py --set YS-02 --order ORD_03 --run` |

---

## 三、新款式上新 6 步标准流程

### 第 1 步：初始化目录骨架
```powershell
python scripts/new_set.py --set YS-05 --name "款式中文简称"
```
自动创建 `sets/YS-05/00_raw_ingest ~ 05_delivery_zip` 隔离目录与 `config/ys05_defaults.json` 骨架。

### 第 2 步：母版生成（双路径择一）
- **路径 A — 外部成品原料图拆件入库**（适用于手绘插画 / 水彩材质类，如 `YS-01` / `YS-02` / `YS-03`）：
  1. 将原图放入 `sets/YS-05/00_raw_ingest/`；
  2. 扩展或运行 `python scripts/ingest_asset.py --sku YS-05`：按纯白连通域拆件、擦除模拟灰线、清洗占位字、提取平滑防回环闭合 1:1 矢量刀线、写入 `config/ys05_defaults.json` 并落盘至 `02_master/`。
- **路径 B — 纯代码 + 矢量 SVG 原生生成 100 DPI 母版**（适用于强排版 / 报纸手账 / 几何撞色 / 多配件板类，如 `YS-04`）：
  1. 编写 `scripts/generate_ys05_masters.py`，嵌入 `assets/fonts/` 中的 SIL OFL 开源字体，通过 Playwright PDF → PyMuPDF 100 DPI 无损栅格化输出无 Alpha RGB 母版图与 `*_template.svg` 至 `02_master/`；
  2. 动态文字位在 `02_master/` 底图上**严格留白**，由 `build_order.py` 动态叠加避免重影；
  3. 若单块配件板包含多个独立异形切割件（如 7 根活页环），在 `config/ys05_defaults.json` 该板件中声明 `"expected_cutline_paths": N`（老款式保持默认 `1` 绝不放宽）。

### 第 3 步：首单建单与严格商用验收（`TEST_001`）
```powershell
# 改字款示例
python scripts/new_order.py --set YS-05 --order TEST_001 --recipient "默认称呼" --force --run
```
- 核对 `qa_check.py --strict-commercial` 输出达到 **`WARN=0, FAIL=0`**；
- **必须额外验证长字防溢出**：用 5~8 字长称呼跑一次临时订单确认 `overflow=False`，验证完毕彻底清理临时测试订单。

### 第 4 步：实景效果图合成（双引擎 + 3 套标准场地规范）
- **引擎 A — 精准 1:1 代码合成**（适合纯色空房比例展示，复用 `assets/scenes/hotel_private_room_3x4.jpg`，净墙 `x=12.5%~90%`、中心 `x=0.512`、`--floor-y 0.79 --light-side right`）：
  ```powershell
  python scripts/render_scene.py --set YS-05 --order TEST_001 --floor-y 0.79 --light-side right
  ```
- **引擎 B — Nano Banana 摄影级真拍实景（爆款主图推荐）**：
  1. 先导出无水印满幅拼装参考板（保证文字与排版 100% 精准）；
  2. 调用生图模型按款式色系匹配以下 **3 套固定工作室场地**拍摄 3:4 实景氛围图（底部左右配克制前景花艺/气球遮挡边角，不挡文字、不加地贴）：
     - **场地 1 · 深胡桃木暖灯宴会厅**（深木护墙板 + 竖向暖灯带 + 顶射灯 + 右白纱帘）：专配白底/浅色大字报、手账报刊、成人高反差生日款（如 `YS-04`）；
     - **场地 2 · 韩系采光奶油包厢**（浅暖燕麦墙 + 原木格栅 + 白纱帘自然光）：专配暖红/烘焙/彩绘异形立牌、周岁宝宝款（如 `YS-01`、`YS-02`、`YS-03`）；
     - **场地 3 · 轻复古法式石膏线客厅**（暖白石膏线背景墙 + 柔和窗光）：专配法式蝴蝶结、香槟复古、甜美少女系。
  3. 逐字目检无错字后，通过 `--staged-photo` 统一叠加品牌斜向水印与底部磨砂免责条：
     ```powershell
     python scripts/render_scene.py --set YS-05 --order TEST_001 --staged-photo "<raw_staged.jpg>" --footer-note "YS-05 款式名 · 实景氛围示意｜仅售KT板电子设计稿，不含花艺/气球等实体道具"
     ```
- **两档上新节奏（批量复刻提效）**：
  - **A 档（主力款全套）**：完整跑完母版 → 交付包 → 刀线 → 真拍实景 → 双图菜单 → `verify_all.py`；
  - **B 档（测款快出）**：批量测流量时，先出「真拍实景主图 + 水印」发小红书测点赞私信，跑出询单后再立即补齐 100 DPI 交付母版与 1:1 刀线。
- 所有实景预览均隔离输出至 `sets/<SKU>/04_showcase_xhs/scene_mockups/<SLUG>_scene_preview.png/.jpg`，绝不污染 `05_delivery_zip/`。

### 第 5 步：强制人工视觉目检闭环（绝不跳过）
用看图工具逐张核对以下 4 类图像，如有瑕疵（字体单薄、缺字豆腐块 `□`、阴影方向错误、孔位偏心、压到左格栅/右纱帘、刀线毛刺）**立即微调重跑**：
1. `03_orders/TEST_001/output_print/*_print.png`（确认动态文字位置、字重与背景协调度）；
2. `03_orders/TEST_001/qa_visual/qa_overlay_main.png` 与 `qa_overlay_standees.png`（确认 1:1 刀线贴合与标注框无溢出）；
3. `04_showcase_xhs/YS05_TEST_001_xhs_showcase.png`（确认 3:4 拆件总览排版与品牌水印）；
4. `04_showcase_xhs/scene_mockups/YS05_scene_preview.png`（与参考图逐项对比比例、接地阴影与整体氛围）。

### 第 6 步：上架双视图离线电子菜单、全量回归与 Git 备份
1. 在 `config/menu_catalog.json` 新增款式条目（`sort_order`、`visible: true`、`category`、`badge`、`price`、`description`）；
2. 运行全量回归脚本，一次性验证**全部已有款式 + 新款式 + 单文件离线双图菜单**：
   ```powershell
   python scripts/verify_all.py
   ```
   确认全部达到 **`OVERALL: ALL GREEN (PASS)`**（`WARN=0, FAIL=0`），`menu_site/index.html` 为单文件 Base64 内嵌且 0 外链、实景/拆件切换正常；
3. 检查 `git status --short` 确认无任何二进制/素材漏网后，仅提交代码、配置与文档并推送私有仓库。

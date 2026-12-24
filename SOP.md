# KT Board Studio 日常接单与版本维护 SOP（v1.0 方式 A）

> **工作根目录**：`D:\Projects\kt-board-studio`  
> **安全红线**：买家仅收 `05_delivery_zip/` 下的交付 ZIP；`00_raw_ingest/`、`01_ref/`、`02_master/`、`qa_visual/`、`assets/fonts/`、`assets/icc/`、`config/`、`input_photos/` **严禁外发**。

---

## 一、日常一键接单（推荐主流程：`new_order.py --run`）

### 1. 照片定制款（如 `YS-01`：自动自然排序、EXIF 矫正、建单并全量验收）
```powershell
cd D:\Projects\kt-board-studio
python scripts/new_order.py --set YS-01 --order ORD_20261222_01 --nickname "小糯米" --photos-dir "D:\path\to\client_photos" --run
```
- 自动校验订单号防覆盖、校验照片数量是否严格等于槽位数（`12` 张）、规范化拷贝为 `01.jpg`~`12.jpg`，并自动串联 `build_order.py` → `pack_and_watermark.py` → `qa_check.py --strict-commercial`。
- 超长 6–8 字中文昵称会自动缩字号防溢出；若单张照片短边低于 `100 DPI` 槽位需求会输出低清 `WARN`。

### 2. 固定成品款（如 `YS-02`：无需昵称与照片，一键出包验收）
```powershell
cd D:\Projects\kt-board-studio
python scripts/new_order.py --set YS-02 --order ORD_20261222_02 --run
```

### 3. 3 分钟人工体检后交付
确认终端输出 **`WARN=0, FAIL=0`**，快速目检 `sets\<SKU>\03_orders\<ORDER_ID>\qa_visual\`：
- `qa_overlay_main.png`（主板刀线、照片朝向/顺序与昵称位置）
- `qa_overlay_spoon_fork.png` 或 `qa_overlay_standees.png`（异形立牌白边刀线）
- `qa_crop_1to1_detail.png`（1:1 原像素字体与边缘清晰度）

确认无误后，**仅发送**：
- `sets\<SKU>\05_delivery_zip\<SKU无连字符>_<ORDER_ID>_delivery.zip`

> 如修改了某已建订单的 `order.json`（如改昵称微调 `photo_adjustments`），直接重跑：  
> `python scripts/run_order.py --set YS-01 --order ORD_20261222_01`

---

## 二、上新款式（聊天框零干预全自动托管模式）

> 完整规则见：[docs/REPLICATE_SKU_SOP.md](docs/REPLICATE_SKU_SOP.md)（底层工程细节参见 [docs/AUTO_ADD_SKU_SOP.md](docs/AUTO_ADD_SKU_SOP.md)）。

### 1. 日常上新主流程（直接发图托管）
1. **直接发参考图进聊天框**（1 张或多张）；系统自动归档至 `sets\YS-XX\00_raw_ingest\`（已被 `.gitignore` 忽略；若未传图会立即提醒重传，绝不猜图）。
2. **全程零打扰自动完成**：
   - 自动顺延 `YS-XX` 编号、拟定 4~8 字中文名并归类（`生日周岁 / 订婚迎宾 / 圣诞节 / 新春年会 / 长辈寿宴 / 主题派对`）；
   - 自动判定模式并写入**正式阶梯价**（不标“示例价”）：
     - `fixed_set`（0 照片 0 改字）→ **`¥39`**
     - `text_custom`（0 照片仅改字）→ **`¥49`**
     - `photo_custom`（1~6 张照片）→ **`¥59`**
     - `photo_custom`（7 张及以上照片）→ **`¥68`**
   - 自动按最稳路线重建 100 DPI 母版 + 1:1 矢量刀线 + 酒店实景图（额度暂满时自动降级 `render_scene.py` 先出 1:1 实景并标注「待补氛围大片」）+ 自我目检返工；
   - 自动跑通 `TEST_001`（`--strict-commercial` `WARN=0, FAIL=0`）、更新 `config\menu_catalog.json`、重编本地 `menu_site\index.html` 并跑通 `python scripts/verify_all.py`。
3. **停在终审门禁（严禁擅自上线）**：
   - 全绿后仅呈交「终审验收单」（SKU 汇总表 + 实景/拆件/本地菜单链接 + `verify_all.py` 摘要），**绝不提前跑 `publish_menu.py` 或 `git push`**。
   - 用户确认「通过 / 上线」后，再一键同步公网菜单并推送私有库。

### 2. 手动命令行初始化参考（如需手工操作）
```powershell
cd D:\Projects\kt-board-studio
python scripts/new_set.py --set YS-05 --name "新款主题名称"
python scripts/ingest_asset.py --sku YS-05
python scripts/run_order.py --set YS-05 --order TEST_001
```

---

## 三、离线电子选款菜单更新与公网发布（`menu_site/`）

1. 编辑 `config\menu_catalog.json` 中的 `items`（调价改 `price`、排序改 `sort_order`、上下架改 `visible: true/false`）。
2. 一键重新生成零外链离线单文件目录：
```powershell
cd D:\Projects\kt-board-studio
python scripts/build_menu.py
```
- 仅从 `sets\<SKU>\04_showcase_xhs\` 读取带水印图，压缩内嵌生成单文件 `menu_site\index.html`（0 外链）。
3. 一键同步发布至独立公开 GitHub Pages 菜单库（**只推 `index.html` 与 `.nojekyll`，绝不触碰私有源码库**）：
```powershell
cd D:\Projects\kt-board-studio
python scripts/publish_menu.py
```
- 公开选款网址：`https://mainxiao990-hub.github.io/form-mood-menu/`

---

## 四、全量回归验收与本地 Git 版本保护

### 1. 改动脚本或配置后，一键全量回归
```powershell
cd D:\Projects\kt-board-studio
python scripts/verify_all.py
```
- 自动扫描全部 `sets\YS-*` 执行 `run_order.py --order TEST_001` 与 `build_menu.py`，只要任一款式出现 `WARN > 0`、`FAIL > 0` 或菜单异常立即返回非零退出码。

### 2. 本地 Git 常用提交与回滚速查（仅追踪代码/配置/文档，所有素材与大文件已忽略）
```powershell
# 查看当前改动状态与差异
git status
git diff

# 确认 verify_all.py 全绿后提交版本快照
git add scripts/ config/ SOP.md README.md .gitignore
git commit -m "feat: add YS-03 config and update menu"

# 查看历史快照
git log --oneline -n 10

# 误改单个脚本或配置时，一键还原到最近一次提交
git checkout -- scripts/build_order.py

# 放弃全部未提交改动（谨慎使用）
git reset --hard HEAD
```

---

## 五、常用可选参数
- **ICC 专色 CMYK 输出**（先将印刷 ICC 放入 `assets\icc\`）：
  `python scripts/run_order.py --set YS-01 --order ORD_20261222_01 --color-mode cmyk`
- **重刷小红书 `01_ref/` 概念图批量水印**：
  `python scripts/pack_and_watermark.py --set YS-01 --order TEST_001`

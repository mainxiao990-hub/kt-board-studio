# KT Board Studio (`YS-01` 方式 A 最小闭环)

个人本地独立运行的 KT 板定制交付工程（与公司环境完全隔离）。
当前围绕首款样品 **`YS-01`（奶油蓝手绘蛋糕 · 12月龄周岁宴：主板 + 左勺贴片 + 右叉贴片）** 跑通**方式 A（代改字填图后交付印刷成品包，可编辑母版绝不外发）**。

## 目录结构
- `assets/fonts/`：手动放置已确认可商用的字体文件（**禁止拷贝微软雅黑等系统商业字体**）
- `assets/watermark_logo/`：个人品牌水印配置（及可选透明水印 PNG）
- `config/ys01_defaults.json`：`YS-01` 落地背景板尺寸（主板 `1700×2100mm` + `10mm` 出血，左勺/右叉 `280×720mm` + `10mm` 出血，默认 `100 DPI`）、12 槽位与安全隔离规则
- `scripts/build_order.py`：替换昵称 + 自动裁切填入 12 张月龄照 + 导出印刷大图与独立矢量刀线
- `scripts/pack_and_watermark.py`：生成印前说明单、3:4 (`1080×1440`) 带斜向水印小红书展示图（支持批量处理 `01_ref/` 多张 3:4 概念图）、并打买家交付 ZIP 包
- `scripts/qa_check.py`：自动验收尺寸、像素、出血、透明通道、刀线矢量性与交付包安全隔离
- `sets/YS-01/02_master/`：**仅本地留存**的母版框架 SVG 与 Figma 精修指南（严禁外发）
- `sets/YS-01/03_orders/<ORDER_ID>/`：单笔订单输入照片、`order.json` 与输出印刷件
- `sets/YS-01/04_showcase_xhs/`：带斜向半透明水印的 3:4 小红书展示图
- `sets/YS-01/05_delivery_zip/`：最终发给买家的交付 ZIP（不含母版、配置、字体与原始照片）

## 极简操作流程（Windows PowerShell）

### 1. 跑通测试单 `TEST_001`
```powershell
cd D:\Projects\kt-board-studio
python scripts/build_order.py --order TEST_001
python scripts/pack_and_watermark.py --order TEST_001
python scripts/qa_check.py --order TEST_001
```

### 2. 新建真实客户订单（例如 `order_001`）
1. 复制 `sets\YS-01\03_orders\TEST_001` 为 `sets\YS-01\03_orders\order_001`。
2. 清空 `input_photos\`，放入客户提供的 12 张月龄照片（命名与格式不限，脚本按自然序排列；也可在 `order.json` 中指定 `photo_mapping`）。
3. 编辑 `order.json` 修改 `order_id`、`baby_nickname`、`subtitle` 与 `brand_watermark`。
4. 按顺序执行上面 3 条命令（把 `TEST_001` 换成 `order_001`）。
5. `qa_check.py` 全部通过后，仅发送 `sets\YS-01\05_delivery_zip\YS01_order_001_delivery.zip` 给买家。

## 商业交付前的人工确认清单
- [ ] 在 Figma 中精修 `02_master/` 下的 3 个母版框架与正式异形刀线
- [ ] 将确认可商用的字体文件放入 `assets/fonts/` 并在 `config/ys01_defaults.json` 中配置
- [ ] 在快印店打样确认实体 KT 板色彩与裁切对位

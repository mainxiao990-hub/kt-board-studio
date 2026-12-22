# 商用字体放置说明（`assets/fonts/`）

## 重要红线
1. **严禁拷贝 Windows 系统自带的受版权限制商业字体**（例如微软雅黑 `msyh.ttc`、黑体、方正等未经商业授权字体）用于对外交付的 KT 板印刷成品。
2. 请你本人确认商用授权（如 SIL OFL 1.1 免费商用授权或已购商业授权）后，将字体文件（`.ttf` / `.otf` / `.woff2`）手动放入本目录。

## 推荐常见免费可商用中文字体（请以官方最新授权声明为准）
- **思源黑体 / Source Han Sans CN**（SIL OFL 1.1）
- **思源宋体 / Source Han Serif CN**（SIL OFL 1.1）
- **得意黑 / Smiley Sans**（SIL OFL 1.1）
- **站酷快乐体 / ZCOOL KuaiLe**（免费可商用，适合周岁宴手绘风）
- **霞鹜文楷 / LXGW WenKai**（SIL OFL 1.1）

## 配置方法
1. 将确认可商用的字体文件（如 `ZCOOLKuaiLe-Regular.ttf`）放入本目录 `assets/fonts/`。
2. 在 `config/ys01_defaults.json` 的 `typography.nickname_font_file`（或单个订单 `order.json`）中填写该文件名。
3. 运行 `build_order.py` 时会自动通过 `@font-face` 加载该字体进行栅格化渲染，**绝不会将字体原文件打包进买家的 `05_delivery_zip/` 交付包**。
4. 若本目录暂未放置商用字体，`build_order.py` 仅在本地测试时使用回退字体，且 `qa_check.py` 会明确给出 `[WARN] COMMERCIAL_FONT_NOT_CONFIGURED` 提示，防止漏配上线。

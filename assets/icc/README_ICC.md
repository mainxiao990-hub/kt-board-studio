# ICC 色彩配置文件目录（`assets/icc/`）

用于 `--color-mode cmyk` 专业印前色彩转换（基于 `Pillow ImageCms`）。

- 推荐放入常用印刷标准 CMYK ICC（例如 `JapanColor2001Coated.icc`、`ISOcoated_v2_300_eci.icc` 或合作快印店提供的专机 ICC）。
- 若本目录为空，脚本在 `--color-mode cmyk` 下会**自动保持标准 sRGB 输出**，绝不使用无 ICC 粗暴公式硬转 CMYK，并在印前说明单中如实注明当前为 sRGB。
- 本目录内文件仅限本地使用，**严禁打包进买家交付包**。

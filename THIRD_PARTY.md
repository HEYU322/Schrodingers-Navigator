# Third-party components

This project integrates and adapts components from the following research projects:

| Component | Upstream | Integrated source |
| --- | --- | --- |
| InstructNav | https://github.com/LYX0501/InstructNav | Navigation, mapping, perception wrappers and prompts adapted from the local `InstructNav_dream_0611` snapshot |
| FlashWorld | https://github.com/imlixinyang/FlashWorld | World-model inference code in `FlashWorld/` |
| GLEE | https://github.com/FoundationVision/GLEE | Perception source, configurations and CUDA operators in `thirdparty/GLEE/` |

The local source snapshot did not retain an upstream commit identifier for each component, so no revision identifiers are inferred.

## Integration notes

The bundled FlashWorld copy includes navigation-specific integration changes. It exposes generation to the dream pipeline, removes the standalone UI/demo and automatic installation code, and accepts `WAN_MODEL_PATH` for its backbone. The dream adapter uses `FLASHWORLD_CHECKPOINT_PATH` for the checkpoint.

GLEE includes local Transformers compatibility changes and supports a configurable CLIP path through `GLEE_CLIP_PATH`. Habitat configuration, model endpoints, credentials and output paths are configurable in the navigation code.

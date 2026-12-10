"""Copy the public A6 release into the data volume of your own Modal workspace.

The course mounts its A6 files from a shared environment that independent
learners cannot read. This one-off CPU job downloads the same pinned Hugging
Face release into ``hard-dl-dclm-v1`` so that ``/root/shared_data`` contains
``a6_generalization/v1`` exactly as ``common.REFERENCE_ROOT`` expects.

    uv run python -m experiments.a6_generalization.stage_data
"""

import modal

from modal_utils import (
    MODAL_ENVIRONMENT,
    MODAL_SHARED_DATA_DIR,
    build_image,
    shared_data_volume,
)

REPOSITORY = "kothasuhas/dl_alchemy_a6_generalization"
REVISION = "145bebd16541824ae099735b57a830aeb410c716"
TARGET = f"{MODAL_SHARED_DATA_DIR}/a6_generalization/v1"

app = modal.App("a6-stage-data")
# The project image carries modal_utils and huggingface_hub.
image = build_image()


@app.function(
    image=image,
    volumes={str(MODAL_SHARED_DATA_DIR): shared_data_volume},
    timeout=3600,
)
def stage() -> list[str]:
    from pathlib import Path

    from huggingface_hub import snapshot_download

    snapshot_download(
        REPOSITORY, repo_type="dataset", revision=REVISION, local_dir=TARGET
    )
    shared_data_volume.commit()
    root = Path(TARGET)
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def main() -> None:
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
        files = stage.remote()
    print(f"Staged {len(files)} files under {TARGET}")


if __name__ == "__main__":
    main()

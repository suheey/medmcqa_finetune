"""
merge_activation_plots.py
각 activation 서브폴더(fro_norm, kurtosis, l1_norm, l2_norm, mean, std)의
epoch별 이미지를 하나의 subplot 파일로 합칩니다.

Usage:
  python merge_activation_plots.py --activation_dir output_trimllm_piqa_1b/figs/activation
"""
import argparse
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


def sorted_epoch_files(folder: Path):
    """piqa_N.png 파일을 epoch 번호 순으로 정렬"""
    files = list(folder.glob("*.png"))
    def epoch_num(p):
        m = re.search(r'_(\d+)\.png$', p.name)
        return int(m.group(1)) if m else -1
    return sorted(files, key=epoch_num)


def merge_folder(folder: Path, out_path: Path, ncols: int = 7):
    files = sorted_epoch_files(folder)
    if not files:
        print(f"  [skip] {folder.name}: 이미지 없음")
        return

    n = len(files)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5))
    axes = axes.flatten() if n > 1 else [axes]

    for i, fpath in enumerate(files):
        img = mpimg.imread(str(fpath))
        axes[i].imshow(img)
        m = re.search(r'_(\d+)\.png$', fpath.name)
        epoch = m.group(1) if m else str(i)
        axes[i].set_title(f"Epoch {epoch}", fontsize=10)
        axes[i].axis("off")

    # 남은 axes 숨기기
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Activation {folder.name} — per epoch", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(str(out_path), bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"  저장: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation_dir", required=True,
                        help="figs/activation 경로 (fro_norm/, kurtosis/ 등 서브폴더 포함)")
    parser.add_argument("--ncols", type=int, default=7,
                        help="subplot 열 수 (기본 7)")
    args = parser.parse_args()

    act_dir = Path(args.activation_dir)
    if not act_dir.exists():
        print(f"ERROR: {act_dir} 가 존재하지 않습니다.")
        return

    out_dir = act_dir / "combined"
    out_dir.mkdir(exist_ok=True)

    subfolders = sorted([d for d in act_dir.iterdir() if d.is_dir() and d.name != "combined"])
    print(f"발견된 서브폴더: {[d.name for d in subfolders]}")

    for folder in subfolders:
        print(f"\n[{folder.name}] 처리 중...")
        out_path = out_dir / f"{folder.name}_combined.png"
        merge_folder(folder, out_path, ncols=args.ncols)

    print(f"\n완료. 결과: {out_dir}/")


if __name__ == "__main__":
    main()

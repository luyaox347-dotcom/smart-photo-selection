"""Run the relocated handoff with the bundled sample or a user-selected testA."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _validate_testa(value: str) -> Path:
    text = value.strip().strip('"').strip("'")
    if not text:
        raise ValueError("请输入 testA 总文件夹路径。")
    dataset = Path(text).expanduser().resolve()
    if not dataset.is_dir():
        raise ValueError(f"文件夹不存在：{dataset}")
    extensions = {".jpg", ".jpeg", ".png"}
    groups = [
        folder for folder in dataset.iterdir() if folder.is_dir() and any(
            image.is_file() and image.suffix.lower() in extensions for image in folder.iterdir()
        )
    ]
    if not groups:
        raise ValueError("请选 testA 的总文件夹。打开它应能看到 A01、A02 等组目录。")
    for folder in groups:
        matches = [image for image in folder.iterdir() if image.is_file() and image.name.casefold() == "gt.jpg"]
        if len(matches) != 1:
            raise ValueError(f"{folder.name} 中缺少唯一的 GT.jpg，请确认选的是有标注的 testA。")
    return dataset


def _menu() -> tuple[str, str | None, bool]:
    print("\n智能选片 · 成员 C 交接运行\n")
    print("1  自检，使用随包示例验证美学评分与本地复核")
    print("2  运行 testA，选择自己电脑上的测试集")
    print("0  退出")
    while True:
        action = input("选择 1、2 或 0：").strip()
        if action == "1":
            return "sample", None, True
        if action == "0":
            return "exit", None, False
        if action == "2":
            folder = input("粘贴 testA 文件夹路径，Windows 可直接拖入文件夹：")
            review = input("运行 Qwen 复核？输入 y 启用，直接回车使用基础排序：").strip().lower()
            return "testa", folder, review in {"y", "yes", "是"}
        print("请输入 1、2 或 0。")


def _run_self_test(output: Path, work: Path, review: bool) -> int:
    import pytest

    from scripts.run_c_experiment import DEFAULT_SAMPLES, run_sample

    with TemporaryDirectory(prefix="check-", dir=work) as temporary:
        pytest_code = pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp", str(Path(temporary) / "pytest"), "tests"])
        if pytest_code:
            print("自动化自检失败，请保留以上终端信息给组员。")
            return 1
    result = run_sample(DEFAULT_SAMPLES, output, work, review=review)
    counts = result["status_counts"]
    print(f"评分样例 {counts.get('success', 0)} 张成功，{counts.get('error', 0)} 张按清单拒绝。")
    passed = result["expected_status_match"]
    if review:
        reviews = result["review_pilot"]["results"]
        succeeded = sum(row["status"] == "success" and row["requests"] == 1 for row in reviews)
        print(f"本地 Qwen 复核 {succeeded}/{len(reviews)} 次成功。")
        for row in reviews:
            if row["error"]:
                print(row["error"])
        passed = passed and succeeded == len(reviews) == 2
    print("自检通过。" if passed else "自检有未通过的项目。")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--self-test", action="store_true", help="Run tests and real inference on bundled examples.")
    action.add_argument("--test-a", metavar="DIRECTORY", help="Run prediction and then match the testA labels.")
    parser.add_argument("--with-review", action="store_true", help="Enable local Qwen review on testA.")
    parser.add_argument("--without-review", action="store_true", help="Check the NIMA path on its own.")
    args = parser.parse_args()

    launch_directory = Path.cwd()
    try:
        if args.self_test:
            dataset, review = None, not args.without_review
        elif args.test_a is not None:
            dataset, review = _validate_testa(args.test_a), args.with_review
        else:
            mode, folder, review = _menu()
            if mode == "exit":
                return 0
            dataset = _validate_testa(folder) if folder is not None else None
        return _run(dataset, review)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"运行遇到问题。{exc}", file=sys.stderr)
        print("请查看包内的《先读我》或运行指南。", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\n运行已结束。")
        return 130
    finally:
        os.chdir(launch_directory)


def _run(dataset: Path | None, review: bool) -> int:
    os.chdir(ROOT)
    name = "testa" if dataset else "selfcheck"
    output = ROOT / "results" / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    work = output / "work"
    work.mkdir(parents=True)
    print(f"本次结果将保存到 {output}", flush=True)
    if dataset is None:
        return _run_self_test(output, work, review)
    from scripts.run_c_experiment import evaluate_test_set, predict_test_set

    predict_test_set(dataset, output, work, review=review)
    summary = evaluate_test_set(output / "testa_predictions.csv", dataset, output)
    print(f"已完成 {summary['group_count']} 组。请打开结果目录中的 testa_comparison.csv。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

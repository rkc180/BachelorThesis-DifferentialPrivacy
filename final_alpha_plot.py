import gc
from pathlib import Path
import argparse
import warnings
import matplotlib.pyplot as plt
import json
from datetime import datetime as dt
from networkCommon import build_model, evaluate, get_device, load_mnist
from OpacusConnect import make_snapped_privacy_engine
import torch
import torch.nn as nn
import time
from dataclasses import dataclass
import statistics

from opacusPYTHON import shutdown_cpu_pools
from pythonImp.snapToGridPreBuiltCache import clear_sampling_caches

from cythonImp.snapToGrid import clear_sampling_caches as clear_sampling_caches_cython
from cythonImp.opacusCYTHON import (
    clear_parallel_caches as clear_parallel_caches_cython,
    get_cached_bitbuffer_bits_used,
    get_total_samples,
)


from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager

FONT_CONFIG = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
}

plt.rcParams.update(FONT_CONFIG)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Plot the most recent plot_data file",
    )

    parser.add_argument(
        "--plot-lots",
        action="store_true",
        help="Plot all lot-size datasets with common x-axis limits",
    )
    return parser.parse_args()

warnings.filterwarnings(
    "ignore",
    message="Full backward hook is firing when gradients are computed with respect to module outputs since no inputs require gradients.*",
    category=UserWarning,
)



def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0

def std(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0

@dataclass(frozen=True)
class BenchmarkConfig:
    lot_size: int = 600
    physical_batch_size: int = 100

    train_subset_size: int = 1024
    test_subset_size: int = 512
    epochs: int = 3

    learning_rate: float = 0.1
    noise_multiplier: float = 1.0
    max_grad_norm: float = 4.0
    delta: float = 1e-5

    snapped_alpha: float = 1.0
    snapped_gamma_a: float = 0.0
    snapped_gamma_b: float = 0.0
    snapped_mass_threshold: float = 0.99


@dataclass(frozen=True)
class BenchmarkCase:
    label: str
    device: torch.device = torch.device("cpu")
    use_snapped: bool = True
    secure_mode: bool = True
    snapped_parallel_workers: int = 1
    snapped_words_per_batch: int = 1 << 20


@dataclass(frozen=True)
class BenchmarkResult:
    label: str

    # config
    alpha: float
    norm: float
    noise_multiplier: float
    lot_size: int

    # run info
    device: str
    total_s: float

    # epoch timing
    epochs: int
    avg_epoch_s: float
    std_epoch_s: float

    # step timing
    steps: int
    avg_step_ms: float
    std_step_ms: float

    # inside optimizer.step()
    avg_clip_ms: float
    avg_add_noise_ms: float
    avg_scale_ms: float
    avg_inner_optimizer_ms: float

    # sampling
    total_bits_used: int
    total_sampled_values: int
    avg_bits_per_sampled_value: float

    # privacy
    epsilon: float

    # quality
    avg_loss: float
    test_accuracy: float


def synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

class OptimizerStepProfiler:
    def __init__(self, optimizer, device: torch.device):
        self.optimizer = optimizer
        self.device = device
        self.clip_times = []
        self.add_noise_times = []
        self.scale_times = []
        self.inner_optimizer_times = []
        self._install()

    def _wrap_method(self, method_name, timing_list):
        original_method = getattr(self.optimizer, method_name)

        def wrapped_method(*args, **kwargs):
            synchronize_if_cuda(self.device)
            start = time.perf_counter()
            try:
                return original_method(*args, **kwargs)
            finally:
                synchronize_if_cuda(self.device)
                timing_list.append(time.perf_counter() - start)

        setattr(self.optimizer, method_name, wrapped_method)

    def _wrap_inner_optimizer_step(self):
        original_step = self.optimizer.original_optimizer.step

        def wrapped_step(*args, **kwargs):
            synchronize_if_cuda(self.device)
            start = time.perf_counter()
            try:
                return original_step(*args, **kwargs)
            finally:
                synchronize_if_cuda(self.device)
                self.inner_optimizer_times.append(time.perf_counter() - start)

        self.optimizer.original_optimizer.step = wrapped_step

    def _install(self):
        self._wrap_method("clip_and_accumulate", self.clip_times)
        self._wrap_method("add_noise", self.add_noise_times)
        self._wrap_method("scale_grad", self.scale_times)
        self._wrap_inner_optimizer_step()

def make_privacy_engine(case: BenchmarkCase, config: BenchmarkConfig):
    if case.use_snapped:
        return make_snapped_privacy_engine(
            alpha=config.snapped_alpha,
            gamma_a=config.snapped_gamma_a,
            gamma_b=config.snapped_gamma_b,
            mass_threshold=config.snapped_mass_threshold,
            use_gpu_bitbuffer=case.device.type == "cuda",
            words_per_batch=case.snapped_words_per_batch,
            cpu_parallel_workers=case.snapped_parallel_workers,
            secure_mode=True,
        )

    return PrivacyEngine(secure_mode=case.secure_mode)


def run_case(case: BenchmarkCase, config: BenchmarkConfig) -> BenchmarkResult:
    train_loader, test_loader = load_mnist(
        train_batch_size=config.lot_size,
        eval_batch_size=config.physical_batch_size,
        train_subset_size=config.train_subset_size,
        test_subset_size=config.test_subset_size,
    )
    model = build_model().to(case.device)

    base_optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
    )

    criterion = nn.CrossEntropyLoss()

    privacy_engine = make_privacy_engine(case, config)

    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=base_optimizer,
        data_loader=train_loader,
        noise_multiplier=config.noise_multiplier,
        max_grad_norm=config.max_grad_norm,
        poisson_sampling=True,
        grad_sample_mode="functorch",
    )

    step_profiler = OptimizerStepProfiler(optimizer, case.device) # Check times inside each step of the optimizer

    epoch_times = []
    step_times = []
    losses = []

    model.train()

    synchronize_if_cuda(case.device)

    total_start = time.perf_counter()

    for cur_epoch in range(config.epochs):
        synchronize_if_cuda(case.device)

        epoch_start = time.perf_counter()

        if cur_epoch < 10:
            # Linearly interpolate learning rate from config.learning_rate to 0.052
            start_lr = config.learning_rate
            end_lr = 0.052
            # map cur_epoch in [0,9] to t in [0,1]
            t = cur_epoch / 9
            lr = start_lr + (end_lr - start_lr) * t
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            print(f"Epoch {cur_epoch}/{config.epochs}, learning rate: {optimizer.param_groups[0]['lr']:.4f}")

        with BatchMemoryManager(
            data_loader=train_loader,
            max_physical_batch_size=config.physical_batch_size,
            optimizer=optimizer,
        ) as memory_safe_train_loader:

            for images, labels in memory_safe_train_loader:
                images = images.to(case.device)
                labels = labels.to(case.device)

                optimizer.zero_grad()

                logits = model(images)
                loss = criterion(logits, labels)

                loss.backward()

                synchronize_if_cuda(case.device)

                step_start = time.perf_counter()
                optimizer.step()

                synchronize_if_cuda(case.device)

                # Count only real logical DP updates, not skipped physical steps
                if not optimizer._is_last_step_skipped:
                    step_times.append(time.perf_counter() - step_start)

                losses.append(loss.item())

        synchronize_if_cuda(case.device)

        epoch_times.append(time.perf_counter() - epoch_start)

    synchronize_if_cuda(case.device)

    total_s = time.perf_counter() - total_start

    test_accuracy = evaluate(model, test_loader, case.device)
    total_bits_used, _ = get_cached_bitbuffer_bits_used()
    total_sampled_values = get_total_samples()
    avg_bits_per_sampled_value = (
        total_bits_used / total_sampled_values
        if total_sampled_values
        else 0.0
    )

    return BenchmarkResult(
        alpha = config.snapped_alpha,
        norm = config.max_grad_norm,
        noise_multiplier = config.noise_multiplier,
        lot_size = config.lot_size,

        label=case.label,

        device=case.device.type,
        total_s=total_s,

        epochs=len(epoch_times),
        avg_epoch_s=mean(epoch_times),
        std_epoch_s=std(epoch_times),

        steps=len(step_times),
        avg_step_ms=mean(step_times) * 1000,
        std_step_ms=std(step_times) * 1000,

        avg_clip_ms=mean(step_profiler.clip_times) * 1000,
        avg_add_noise_ms=mean(step_profiler.add_noise_times) * 1000,
        avg_scale_ms=mean(step_profiler.scale_times) * 1000,
        avg_inner_optimizer_ms=mean(step_profiler.inner_optimizer_times) * 1000,

        total_bits_used=total_bits_used,
        total_sampled_values=total_sampled_values,
        avg_bits_per_sampled_value=avg_bits_per_sampled_value,

        epsilon=privacy_engine.get_epsilon(delta=config.delta),

        avg_loss=mean(losses),
        test_accuracy=test_accuracy,
)

LABEL_W = 70

RUN_INFO_W = 8 + 1 + 10
EPOCH_W = 8 + 1 + 14 + 1 + 14
STEP_W = 8 + 1 + 14 + 1 + 14
INNER_STEP_W = 10 + 1 + 10 + 1 + 10 + 1 + 13
PRIVACY_W = 9
QUALITY_W = 10 + 1 + 10


def print_header() -> None:
    group_row = " | ".join(
        [
            f"{'label':<{LABEL_W}}",
            f"{'run info':^{RUN_INFO_W}}",
            f"{'epoch timing':^{EPOCH_W}}",
            f"{'step timing':^{STEP_W}}",
            f"{'inside optimizer.step()':^{INNER_STEP_W}}",
            f"{'privacy':^{PRIVACY_W}}",
            f"{'quality':^{QUALITY_W}}",
        ]
    )

    column_row = " | ".join(
        [
            f"{'run':<{LABEL_W}}",
            f"{'device':^8} {'total_s':^10}",
            f"{'epochs':^8} {'avg_epoch_s':^14} {'std_epoch_s':^14}",
            f"{'steps':^8} {'avg_step_ms':^14} {'std_step_ms':^14}",
            f"{'clip_ms':^10} {'noise_ms':^10} {'scale_ms':^10} {'inner_opt_ms':^13}",
            f"{'epsilon':^9}",
            f"{'loss':^10} {'acc':^10}",
        ]
    )

    print(group_row)
    print(column_row)
    print("-" * len(column_row))


def print_result(result: BenchmarkResult) -> None:
    row = " | ".join(
        [
            f"{result.label:<{LABEL_W}}",
            f"{result.device:^8} {result.total_s:^10.3f}",
            f"{result.epochs:^8} {result.avg_epoch_s:^14.3f} {result.std_epoch_s:^14.3f}",
            f"{result.steps:^8} {result.avg_step_ms:^14.3f} {result.std_step_ms:^14.3f}",
            f"{result.avg_clip_ms:^10.3f} "
            f"{result.avg_add_noise_ms:^10.3f} "
            f"{result.avg_scale_ms:^10.3f} "
            f"{result.avg_inner_optimizer_ms:^13.3f}",
            f"{result.epsilon:^9.4f}",
            f"{result.avg_loss:^10.4f} {result.test_accuracy:^10.4f}",
        ]
    )

    print(row)


def print_best_snapped(results: list[BenchmarkResult], device_name: str) -> None:
    snapped_results = [
        result for result in results
        if result.label.startswith("Snapped")
    ]

    if not snapped_results:
        return

    best = min(snapped_results, key=lambda result: result.avg_step_ms)

    print()
    print(f"Best snapped run on {device_name}")
    print("-" * 80)
    print(f"Run:              {best.label}")

def save_results(results: list[BenchmarkResult], filename: str) -> None:
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with open(filename, "w") as f:
        json.dump([result.__dict__ for result in results], f, indent=4)


def run_device(
    *,
    device: torch.device,
    config: BenchmarkConfig,
    workers: int,
    words_per_batch: int,
) -> list[BenchmarkResult]:
    print()
    print(f"{device.type.upper()} BENCHMARK")
    print_header()

    results: list[BenchmarkResult] = []

    case = BenchmarkCase(
                    label=f"Snapped using CSPRNG, sampling workers={workers}, buffer words={words_per_batch}",  
                    device=device,
                    snapped_parallel_workers=workers,
                    snapped_words_per_batch=words_per_batch,
        )
    print(f"\nRunning case: {case.label}")

    # Reset python/cython caches
    clear_sampling_caches()
    shutdown_cpu_pools()

    clear_sampling_caches_cython()
    clear_parallel_caches_cython()
    
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = run_case(case, config)

    if case.use_snapped:
        total_bits_used, worker_bits_used = get_cached_bitbuffer_bits_used()
        print(f"Bits used: {total_bits_used:,d}")
        # print(f"Bits used per worker: {worker_bits_used}")
        print(f"Total sampled values: {get_total_samples():,d}")
        print(f"Average bits per sampled value: {total_bits_used / get_total_samples():.2f}")
        print("the accuracy is;", result.test_accuracy)

    print_result(result)

    return result


def run_config(config: BenchmarkConfig, device) -> None:
    # Cython best speed hyperparameters
    workers = 16
    words_per_batch = 1 << 16

    print(
        f"Benchmark: lot_size={config.lot_size}, "
        f"physical_batch_size={config.physical_batch_size}, "
        f"train_subset_size={config.train_subset_size}, "
        f"test_subset_size={config.test_subset_size}, "
        f"epochs={config.epochs}, "
        f"noise_multiplier={config.noise_multiplier}, "
        f"max_grad_norm={config.max_grad_norm}"
    )

    result = run_device(
        device=device,
        config=config,
        workers=workers,
        words_per_batch=words_per_batch,
    )

    return result

def print_plot(x, y, timestamp, use_lot=False, lot_size=0, xlim=None, print_line=False):
    output_dir = Path("results/alpha_plot")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o", color="#901a1e")

    if use_lot:
        alpha_expr = r"$\frac{\alpha}{z \cdot C \cdot L}$"
        title_expr = r"Test accuracy as a function of $\frac{\alpha}{z \cdot C \cdot L}$"
        name_suffix = f"alpha_over_z_C_L"
    else:
        alpha_expr = r"$\frac{\alpha}{z \cdot C}$"
        title_expr = r"Test accuracy as a function of $\frac{\alpha}{z \cdot C}$"
        name_suffix = "alpha_over_z_C"

    plt.xlabel(alpha_expr)
    plt.ylabel("Test accuracy")
    plt.ylim(0, 1)
    plt.yticks([i / 10 for i in range(11)])

    if xlim is not None:
        plt.xlim(0, xlim)
    else:
        plt.xlim(-0.005, max(x) + 0.1)

    plt.title(
        title_expr,
        pad = 8
    )   

    plt.grid(True)

    if lot_size > 0:
        plt.text(
            0.965,
            0.965,
            f"Lot size (L) = {lot_size}",
            transform=plt.gca().transAxes,
            va="top",
            ha="right",
            multialignment="left",
            fontsize=10.5,
            linespacing=1.35,
            bbox={
                "boxstyle": "round,pad=0.5",
                "facecolor": "#ffffff",
                "edgecolor": "#d1d5db",
                "linewidth": 0.9,
                "alpha": 0.94,
            },
        )

    plt.tight_layout()
    if print_line:
        plt.axvline(x=0.0066326530612, color="#2563eb", linestyle="--", linewidth=1)

    if xlim is not None:
        plt.savefig(
            output_dir / f"lot={lot_size}_accuracy_vs_{name_suffix}_{timestamp}_trunc_0_{xlim:g}.png",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.04,
        )
    else:
        plt.savefig(
            output_dir / f"lot={lot_size}_accuracy_vs_{name_suffix}_{timestamp}.png",
            dpi=600,
            bbox_inches="tight",
            pad_inches=0.04,
        )
    plt.close()

if __name__ == "__main__":
    args = parse_args()

    if args.plot_lots:
        plot_data_files = sorted(
            Path("results/alpha_plot").glob("lot=*plot_data_*.json")
        )

        if not plot_data_files:
            raise FileNotFoundError("No plot data files found")
        global_max_x = 0
        global_max_x_lot = 0

        # Determine common x-axis limits
        for plot_data_file in plot_data_files:
            with plot_data_file.open() as f:
                data = json.load(f)

            x = [
                d["alpha"] / (
                    d["noise_multiplier"]
                    * d["norm"]
                )
                for d in data
            ]

            x_lot = [
                d["alpha"] / (
                    d["noise_multiplier"]
                    * d["norm"]
                    * d.get("lot_size", 1)
                )
                for d in data
            ]

            global_max_x = max(global_max_x, max(x))
            global_max_x_lot = max(global_max_x_lot, max(x_lot))

        zoom_xlim = 0.03 * global_max_x
        zoom_xlim_lot = 0.02 * global_max_x_lot

        # generate plots
        for plot_data_file in plot_data_files:

            timestamp = plot_data_file.stem.split("plot_data_", 1)[1]

            with plot_data_file.open() as f:
                data = json.load(f)

            pairs = sorted(
                (
                    d["alpha"] / (
                        d["noise_multiplier"]
                        * d["norm"]
                    ),
                    d["test_accuracy"],
                )
                for d in data
            )

            pairs_with_lot = sorted(
                (
                    d["alpha"] / (
                        d["noise_multiplier"]
                        * d["norm"]
                        * d.get("lot_size", 1)
                    ),
                    d["test_accuracy"],
                )
                for d in data
            )

            x, y = zip(*pairs)
            x_lot, y_lot = zip(*pairs_with_lot)

            lot_size = data[0].get("lot_size", 0)

            print_plot(
                x, y,
                timestamp=timestamp,
                use_lot=False,
                lot_size=lot_size,
                xlim=1.05 * global_max_x,
            )

            print_plot(
                x_lot, y_lot,
                timestamp=timestamp,
                use_lot=True,
                lot_size=lot_size,
                xlim=1.05 * global_max_x_lot,
            )

            print_plot(
                x, y,
                timestamp=timestamp,
                use_lot=False,
                lot_size=lot_size,
                xlim=zoom_xlim,
            )

            print_plot(
                x_lot, y_lot,
                timestamp=timestamp,
                use_lot=True,
                lot_size=lot_size,
                xlim=zoom_xlim_lot,
                print_line=True,
            )
        

    elif args.plot:
        plot_data_file: Path
        print("Plotting mode: looking for latest plot_data_*.json file in results/alpha_plot...")
        plot_data_files = list(Path("results/alpha_plot").glob("plot_data_*.json"))

        if not plot_data_files:
            raise FileNotFoundError("No plot_data_*.json files found, please run without --plot to generate data or --file to specify a data file")
        
        plot_data_file = max(plot_data_files, key=lambda path: path.stat().st_mtime)
        
        timestamp = plot_data_file.stem.split("plot_data_", 1)[1]

        with plot_data_file.open() as f:
            data = json.load(f)
            pairs = sorted(
                [
                    (
                        d["alpha"] / (
                            d["noise_multiplier"]
                            * d["norm"]
                        ),
                        d["test_accuracy"],
                    )
                    for d in data
                ]
            )
            pairs_with_lot = sorted(
                [
                    (
                        d["alpha"] / (
                            d["noise_multiplier"]
                            * d["norm"]
                            * d.get("lot_size", 1)
                        ),
                        d["test_accuracy"],
                    )
                    for d in data
                ]
            )

            x, y = zip(*pairs)
            x_lot, y_lot = zip(*pairs_with_lot)

            lot_size = data[0].get("lot_size", 0)

            max_x = max(x)
            max_x_lot = max(x_lot)

            print_plot(x, y, timestamp=timestamp, use_lot=False, lot_size=lot_size, xlim=max_x * 1.05)
            print_plot(x_lot, y_lot, timestamp=timestamp, use_lot=True, lot_size=lot_size, xlim=max_x_lot * 1.05)
            print_plot(x, y, timestamp=timestamp, use_lot=False, lot_size=lot_size, xlim=0.05 * max_x)
            print_plot(x_lot, y_lot, timestamp=timestamp, use_lot=True, lot_size=lot_size, xlim=0.05 * max_x_lot)
   
    else:
        configs = []
        alphas_to_test = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 24, 26, 28, 30, 32, 40, 48, 56, 64, 72, 80, 88, 96, 128, 192, 256, 512, 768]
        for alpha in alphas_to_test:
            train_subset_size = 60000
            configs.append(BenchmarkConfig(
                lot_size=60, # Vary this to see the effect of lot size on the relationship between alpha and accuracy
                physical_batch_size=60,    # memory/computation batch size
                train_subset_size=train_subset_size,
                test_subset_size=10000,
                epochs=10,
                learning_rate=0.1,
                noise_multiplier=2.0,
                max_grad_norm=4.0,
                delta=1e-7,
                snapped_alpha=float(alpha),
                snapped_gamma_a=0.2016536442,
                snapped_gamma_b=0.1091931601,
                snapped_mass_threshold=0.999,
            ))

        results = []
        cuda_device = get_device(use_cpu=False)
        for config in configs:
            print(f"Running with alpha: {config.snapped_alpha}")
            result = run_config(config, device=cuda_device)
            results.append(result)
        save_results(results, f"results/alpha_plot/plot_data_{dt.now().strftime('%Y%m%d_%H%M%S')}.json")

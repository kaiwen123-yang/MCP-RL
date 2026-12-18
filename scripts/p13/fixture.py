"""In-memory CPU integration test. Never touches physical training or qualification receipts."""

from contextlib import redirect_stdout
import os
import inspect
from p07.common import check


def exercise(folder, devnull):
    from p10 import train
    from p13 import course as c
    import torch

    check(
        not torch.cuda.is_available() and os.getenv("W61_SLOTS") == "local-unit-fixture", "CPU mock only"
    )
    src = inspect.getsource(train.trainer)
    # No CUDA graphs exist on a CPU. Replace just the driver selection and capture accounting assertion.
    src = src.replace("v3_many.Report(True, True, False)", "v3_many.Report(True, True, True)")
    left = src.index("    if compiled:\n        stats = report.stats()")
    right = src.index("    records = []", left)
    src = src[:left] + "    if compiled: check(report.cpu,'CPU mock')\n" + src[right:]
    scope = dict(vars(train), c=c, ARMS=c.ARMS, SEEDS=c.SEEDS)
    exec(compile(src, "<synthetic-teacher>", "exec"), scope)
    fn = scope["trainer"]
    specs = [(k, c.PROBE_SEED) for k in c.ARMS]
    with redirect_stdout(devnull):
        # Keep 512 worlds and 32 actions; two updates are sufficient to exercise graph data lifetime.
        scope["PROBE_STEPS"] = 2
        solo = [
            fn([folder("solo" + str(i))], [s], "local-unit", 2, c.BETA, False)[0]
            for i, s in enumerate(specs)
        ]
        packed = fn([folder("pack" + str(i)) for i in range(8)], specs, "local-unit", 2, c.BETA, True)
    for a, b in zip(solo, packed):
        check(a["hash"] == b["hash"] and a["steps"] == b["steps"] == 64, "solo/pack " + a["arm"])
    print(
        c.TRACK,
        "synthetic CPU, eight independent versus packed, 64 optimizer steps, exact state and log equality",
    )


def run():
    from p08 import fast_vector_test as fixture
    from p13 import course

    check(
        not os.getenv("W61_SLOTS") and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "isolated fixture"
    )
    course.setup(os.environ["P13_TRACK"])
    source = inspect.getsource(fixture.test)
    part = source[: source.index("        specs=[('coupled',8111)")]
    namespace = dict(vars(fixture), exercise=exercise)
    exec(compile(part + "        exercise(folder,null)\n", "<fake-plant>", "exec"), namespace)
    namespace["test"]()


if __name__ == "__main__":
    run()

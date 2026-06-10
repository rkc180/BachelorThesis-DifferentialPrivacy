import sys
from pathlib import Path
import torch

# run using python -m Testing.speedTests.runAllSpeedTests
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Testing.speedTests.bitBuffer import main as bitBufferMain
from Testing.speedTests.knuthYaoBuild import main as knuthYaoBuildMain
from Testing.speedTests.knuthYaoSample import main as knuthYaoSampleMain
from Testing.speedTests.buildSymVsAsym import main as buildSymVsAsym
from Testing.speedTests.sampleSymVsAsym import main as sampleSymVsAsym
from Testing.speedTests.rQuantVsrCont import main as rQuantVsrCont

if __name__ == "__main__":
    print(80 * "=")
    print("Running bitBuffer speed test...")
    print(80 * "=")
    bitBufferMain()
    print(80 * "=")
    print("Running Knuth-Yao build speed test...")
    print(80 * "=")
    knuthYaoBuildMain()
    print(80 * "=")
    print("Running Knuth-Yao sample speed test...")
    print(80 * "=")
    knuthYaoSampleMain()
    print(80 * "=")
    print("Running build symmetric vs asymmetric speed test...")
    print(80 * "=")
    buildSymVsAsym()
    print(80 * "=")
    print("Running sample symmetric vs asymmetric speed test...")
    print(80 * "=")
    sampleSymVsAsym()
    print(80 * "=")
    print("Running r quantized vs continuous speed test...")
    print(80 * "=")
    rQuantVsrCont()

from Testing.speedTests.bitBuffer import main as bitBufferMain
from Testing.speedTests.knuthYaoBuild import main as knuthYaoBuildMain
from Testing.speedTests.knuthYaoSample import main as knuthYaoSampleMain
from Testing.speedTests.symVsAsym import main as symVsAsymMain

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
    print("Running symmetric vs asymmetric speed test...")
    print(80 * "=")
    symVsAsymMain()
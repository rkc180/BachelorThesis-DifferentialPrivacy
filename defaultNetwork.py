from __future__ import annotations

from opacus import PrivacyEngine

from networkCommon import run_private_training


def main() -> None:
    secure_mode = True
    privacy_engine = PrivacyEngine(secure_mode=secure_mode)
    run_private_training(privacy_engine=privacy_engine)


if __name__ == "__main__":
    main()

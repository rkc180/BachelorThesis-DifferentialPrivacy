from __future__ import annotations

from OpacusConnector import make_snapped_privacy_engine
from networkCommon import run_private_training


def main() -> None:
    secure_mode = True
    privacy_engine = make_snapped_privacy_engine(
        alpha=1.0,
        secure_mode=secure_mode,
    )
    run_private_training(privacy_engine=privacy_engine)


if __name__ == "__main__":
    main()

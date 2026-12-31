# GitHub 코드 수정 및 재업로드 실습
"""Git 실습용 프로젝트 안내. 실행해도 카메라나 모터를 열지 않습니다."""
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "src" / "destination_drive"
sys.path.insert(0, str(SOURCE))
from pilot import SIDES, config


def main():
    settings = config()
    print("Jetson 목적지 선택형 자율주행 자동차")
    print("기본 속도", settings["base"], "/ 최대 속도", settings["max_speed"])
    directions = {"left": "좌회전", "right": "우회전"}
    for key, name in (("school", "학교"), ("home", "집")):
        print(name, "→", directions[SIDES[key]])


if __name__ == "__main__":
    main()

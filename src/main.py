"""Smart fan startup mode selector. Place beside main_detect.py/main_tracking.py."""
import argparse
import math
import os
from pathlib import Path
import shlex
import sys


def positive(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError('양의 유한한 숫자를 입력하세요.')
    return result


def build_command(root, mode, args):
    yolo = mode == 'yolo'
    script = root / ('main_tracking.py' if yolo else 'main_detect.py')
    model = root / 'models' / ('yolo11n.onnx' if yolo else 'yunet_192.onnx')
    command = [sys.executable, str(script), '--engine', 'opencv',
               '--model', mode, '--model-path', str(model), '--input-size', '192',
               '--threads', '4', '--warmup', '5', '--motor',
               '--hfov', str(args.hfov), '--direction', str(args.direction),
               '--deadband', '0.2' if yolo else '1.0', '--no-save']
    if yolo:
        command += ['--detect-interval', '3']
    if args.max_gap is not None:
        command += ['--max-gap', str(args.max_gap)]
    return command, script, model


def main():
    parser = argparse.ArgumentParser(description='사람 추적 선풍기 모드 선택')
    parser.add_argument('--mode', choices=['yunet', 'yolo'], help='메뉴 없이 모드 선택')
    parser.add_argument('--hfov', type=positive, default=60.0)
    parser.add_argument('--direction', type=int, choices=[-1, 1], default=1)
    parser.add_argument('--max-gap', type=positive, default=None,
                        help='대상 확인 실패 허용 시간(초). 생략하면 기존 실행 파일 설정 유지')
    parser.add_argument('--dry-run', action='store_true', help='명령어만 확인; 장치 실행 안 함')
    args = parser.parse_args()
    if args.hfov >= 180:
        parser.error('HFOV는 180도 미만이어야 합니다.')

    mode = args.mode
    if mode is None:
        print('\n=== 사람 위치 추적 선풍기 ===')
        print('1: YuNet / 얼굴 / 192 / 매 프레임 검출 / 데드밴드 1도')
        print('2: YOLO / 사람 / 192 / 검출+추적(간격 3) / 데드밴드 0.2도')
        print('q: 종료')
        while True:
            choice = input('\n모드를 선택하세요 > ').strip().lower()
            if choice == 'q':
                return
            if choice in ('1', '2'):
                mode = 'yunet' if choice == '1' else 'yolo'
                break
            print('1, 2, q 중 하나를 입력하세요.')

    root = Path(__file__).resolve().parent
    command, script, model = build_command(root, mode, args)
    print(f'\n선택: {mode} | OpenCV | 비양자화 | 모터 켬 | 결과 저장 안 함')
    print(f'HFOV: {args.hfov}도 / 방향: {args.direction}')
    print('실행 명령:', shlex.join(command), flush=True)
    if args.dry_run:
        return
    missing = [str(p) for p in (script, model) if not p.is_file()]
    if missing:
        raise FileNotFoundError('필요한 파일이 없습니다:\n' + '\n'.join(missing))
    print('q/Esc: 프로그램 종료 | s: 각도 유지 | r: 대상 재선택/재개', flush=True)
    print('다른 모드를 사용하려면 종료한 뒤 main.py를 다시 실행하세요.', flush=True)
    # Replace launcher with selected program: only one camera/GPIO owner and one model.
    os.chdir(root)
    os.execv(sys.executable, command)


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\n종료합니다.')
    except OSError as error:
        print(f'[오류] {error}', file=sys.stderr)
        sys.exit(1)

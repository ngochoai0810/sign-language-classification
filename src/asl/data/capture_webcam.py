"""Thu ảnh ký hiệu từ webcam, lưu theo class và theo thành viên.

Phần tự thu thập dữ liệu là điểm được thầy đánh giá cao, nên tool này phải dễ
dùng để cả nhóm thật sự chụp đủ 26 class.

Phím: SPACE chụp 1 | c chụp liên tục | n/p đổi class | q thoát.

Spec: docs/specs/01-data-pipeline.md mục 4
"""

from __future__ import annotations

import logging
import re
import sys
import time
from pathlib import Path

from asl.config import Config

LOG = logging.getLogger(__name__)


def _open_camera(index: int):
    """DirectShow chỉ có trên Windows, Linux cần V4L2, hệ khác để OpenCV tự chọn."""
    import cv2

    backend = {"win32": cv2.CAP_DSHOW, "linux": cv2.CAP_V4L2}.get(
        sys.platform, cv2.CAP_ANY)
    return cv2.VideoCapture(index, backend)

_INDEX_RE = re.compile(r"_(\d+)\.[^.]+$")

#: Ba lượt đi hết bảng chữ cái, mỗi lượt một bối cảnh khác hẳn. Chụp dồn 30
#: ảnh một chữ ở cùng một chỗ là công cốc: bước lọc trùng dùng ngưỡng Hamming
#: <= 3, và 30 ảnh liên tiếp cùng nền chỉ còn sót lại vài tấm.
PASSES = [
    ("Lượt 1", "bàn học, tường sáng", "ban ngày cạnh cửa sổ", "~50 cm"),
    ("Lượt 2", "phòng khác hoặc nền khác hẳn", "đèn bàn", "~30 cm, hơi nghiêng"),
    ("Lượt 3", "buổi tối", "đèn trần", "~80 cm"),
]

GUIDE = """
================== CHỤP ẢNH KÝ HIỆU ==================
  SPACE  chụp 1 ảnh          c  chụp liên tục {burst} ảnh
  n / p  chữ sau / chữ trước q  thoát

  Chụp ĐỦ cả 26 chữ. Đừng chia nhau mỗi người vài chữ —
  chia thì mỗi chữ chỉ có một bàn tay, và mô hình sẽ học
  bàn tay đó thay vì học ký hiệu.

  Chia làm 3 lượt, mỗi lượt đi hết 26 chữ ở một bối cảnh
  khác nhau. KHÔNG chụp dồn 30 ảnh một chữ tại chỗ: bước
  lọc trùng sẽ xoá gần hết.
{passes}
  Chữ I và J giống hệt nhau (nắm tay, ngón út duỗi), chỉ
  khác HƯỚNG: I chĩa lên, J chĩa ngang xuống. G và Z cũng
  vậy với ngón trỏ. Mở bảng tham chiếu ra mà đối chiếu.

  Giữ tay yên một nhịp rồi mới bấm, tránh ảnh nhoè.
  Không để tay chạm viền khung hình.
======================================================
"""


def _format_guide(burst: int) -> str:
    lines = "\n".join(
        f"    {name}: {where}, {light}, {dist}"
        for name, where, light, dist in PASSES
    )
    return GUIDE.format(burst=burst, passes=lines)


def next_index(class_dir: Path, member: str) -> int:
    """Số thứ tự tiếp theo cho <member>_<idx>.jpg, để chạy lại không ghi đè."""
    class_dir = Path(class_dir)
    if not class_dir.is_dir():
        return 1
    best = 0
    for f in class_dir.iterdir():
        if not f.name.startswith(f"{member}_"):
            continue
        m = _INDEX_RE.search(f.name)
        if m:
            best = max(best, int(m.group(1)))
    return best + 1


def count_per_class(root: Path, classes: list[str], member: str) -> dict[str, int]:
    """Đếm ảnh của một thành viên đã có sẵn, để biết còn thiếu chữ nào."""
    root = Path(root)
    out = {}
    for c in classes:
        d = root / c
        out[c] = (
            sum(1 for f in d.iterdir() if f.name.startswith(f"{member}_"))
            if d.is_dir() else 0
        )
    return out


def draw_overlay(frame, class_name: str, class_pos: int, n_classes: int,
                 captured: int, target: int, member: str):
    """Vẽ overlay hướng dẫn và bộ đếm lên frame webcam."""
    import cv2

    h, w = frame.shape[:2]
    pad = 10
    panel_h = 96
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, h - 30), (w, h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    done = captured >= target
    colour = (120, 220, 120) if done else (255, 255, 255)

    cv2.putText(frame, f"CLASS: {class_name}", (pad, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 2, cv2.LINE_AA)
    cv2.putText(frame, f"({class_pos}/{n_classes})", (pad + 210, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Da chup: {captured} / {target}", (pad, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Thanh vien: {member}", (pad, 86),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)

    # Thanh tiến độ của chữ hiện tại.
    bar_w = int(w * 0.35)
    x0 = w - bar_w - pad
    cv2.rectangle(frame, (x0, 28), (x0 + bar_w, 44), (90, 90, 90), 1)
    filled = int(bar_w * min(captured / max(target, 1), 1.0))
    if filled:
        cv2.rectangle(frame, (x0, 28), (x0 + filled, 44), colour, -1)

    cv2.putText(frame, "SPACE chup 1 | c chup lien tuc | n/p doi chu | q thoat",
                (pad, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (220, 220, 220), 1, cv2.LINE_AA)
    return frame


def _save(frame, class_dir: Path, member: str, idx: int) -> Path:
    import cv2

    class_dir.mkdir(parents=True, exist_ok=True)
    path = class_dir / f"{member}_{idx}.jpg"
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return path


def capture(cfg: Config, member: str, target_per_class: int = 30,
            camera: int = 0, burst_count: int = 10,
            burst_delay: float = 0.3) -> dict[str, int]:
    """Mở webcam và thu ảnh vào data/raw/self_collected/<class>/.

    Returns:
        Số ảnh đã chụp mỗi class trong lần chạy này.
    """
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit(
            "cần opencv-python để chụp webcam\n"
            "  cài bằng: pip install opencv-python"
        ) from exc

    classes = list(cfg.data.classes)
    root = Path(cfg.paths.raw_self)
    existing = count_per_class(root, classes, member)

    print(_format_guide(burst_count))
    have = sum(existing.values())
    if have:
        missing = [c for c in classes if existing[c] < target_per_class]
        print(f"  {member} đã có {have} ảnh. Còn thiếu {len(missing)} chữ: "
              f"{' '.join(missing) if missing else '(không)'}\n")

    cap = _open_camera(camera)
    if not cap.isOpened():
        raise SystemExit(f"không mở được webcam số {camera}")

    session = {c: 0 for c in classes}
    i = 0
    # Bắt đầu ở chữ còn thiếu nhiều nhất, khỏi phải bấm n nhiều lần.
    for j, c in enumerate(classes):
        if existing[c] < target_per_class:
            i = j
            break

    window = f"ASL capture - {member}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                LOG.error("không đọc được hình từ webcam")
                break
            frame = cv2.flip(frame, 1)  # soi gương cho dễ canh tay
            cls = classes[i]
            total = existing[cls] + session[cls]
            shown = draw_overlay(frame, cls, i + 1, len(classes),
                                 total, target_per_class, member)
            cv2.imshow(window, shown)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n"):
                i = (i + 1) % len(classes)
            elif key == ord("p"):
                i = (i - 1) % len(classes)
            elif key == ord(" "):
                idx = next_index(root / cls, member)
                _save(frame, root / cls, member, idx)
                session[cls] += 1
            elif key == ord("c"):
                for k in range(burst_count):
                    ok, f2 = cap.read()
                    if not ok:
                        break
                    f2 = cv2.flip(f2, 1)
                    idx = next_index(root / cls, member)
                    _save(f2, root / cls, member, idx)
                    session[cls] += 1
                    live = draw_overlay(f2.copy(), cls, i + 1, len(classes),
                                        existing[cls] + session[cls],
                                        target_per_class, member)
                    cv2.imshow(window, live)
                    cv2.waitKey(1)
                    time.sleep(burst_delay)
    finally:
        cap.release()
        cv2.destroyAllWindows()

    _summary(classes, existing, session, target_per_class, member)
    return session


def _summary(classes, existing, session, target, member) -> None:
    done = sum(session.values())
    print(f"\n  Phiên này: {done} ảnh.")
    short = [(c, existing[c] + session[c]) for c in classes
             if existing[c] + session[c] < target]
    if short:
        print(f"  {member} còn thiếu {len(short)} chữ (mục tiêu {target}/chữ):")
        print("   ", "  ".join(f"{c}={n}" for c, n in short))
    else:
        print(f"  {member} đã đủ {target} ảnh cho cả {len(classes)} chữ.")


def import_from_dir(cfg: Config, src_dir: Path, member: str) -> dict[str, int]:
    """Nạp ảnh chụp bằng điện thoại thay cho webcam.

    Chờ src_dir đã chia sẵn theo chữ: <src_dir>/<A..Z>/*.jpg. Trên điện thoại
    thì tạo 26 thư mục khá cực, nên cách này chỉ là phương án hai; webcam vẫn
    gọn hơn nhiều.
    """
    from asl.data._common import class_dirs, iter_images, link_or_copy

    root = Path(cfg.paths.raw_self)
    found = class_dirs(Path(src_dir))
    added: dict[str, int] = {}

    unknown = sorted(set(found) - set(cfg.data.classes))
    if unknown:
        LOG.warning("bỏ %d thư mục không phải tên chữ: %s",
                    len(unknown), ", ".join(unknown))

    for cls in cfg.data.classes:
        folder = found.get(cls)
        if folder is None:
            continue
        n = 0
        for f in iter_images(folder):
            idx = next_index(root / cls, member)
            link_or_copy(f, root / cls / f"{member}_{idx}{f.suffix.lower()}")
            n += 1
        added[cls] = n
        LOG.info("[%s] nạp %d ảnh", cls, n)

    LOG.info("nạp tổng %d ảnh cho %s", sum(added.values()), member)
    return added


def list_cameras(limit: int = 4) -> list[int]:
    """Các index webcam mở được. Máy có nhiều camera thì chọn bằng --camera."""
    import cv2

    # Dò index không tồn tại thì OpenCV in cảnh báo DSHOW ra stderr; tắt đi
    # cho output sạch, rồi trả lại mức log cũ.
    try:
        prev = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except AttributeError:
        prev = None

    found = []
    for i in range(limit):
        cap = _open_camera(i)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(i)
        cap.release()

    if prev is not None:
        cv2.utils.logging.setLogLevel(prev)
    return found


def selftest(cfg: Config, camera: int = 0, keep: bool = False) -> bool:
    """Kiểm mọi phần của tool trừ vòng lặp phím, không cần ai ngồi bấm.

    Kiểm: mở được camera, đọc được hình, vẽ được overlay, ghi được file, đánh
    số tiếp đúng, và dọn sạch sau khi xong. Phần duy nhất còn lại cần người
    thật là bấm SPACE / c / n / p trong cửa sổ.
    """
    import numpy as np

    try:
        import cv2
    except ImportError:
        print("  THIEU  opencv-python, cai bang: pip install opencv-python")
        return False

    ok_all = True
    classes = list(cfg.data.classes)
    root = Path(cfg.paths.raw_self)
    member = "_selftest"

    cams = list_cameras()
    print(f"  camera mở được: {cams or 'không có'}")
    if camera not in cams:
        print(f"  LỖI   không mở được camera số {camera}")
        return False

    cap = _open_camera(camera)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        print("  LỖI   không đọc được hình")
        return False
    h, w = frame.shape[:2]
    print(f"  đọc được hình {w}x{h}")

    try:
        shown = draw_overlay(frame.copy(), "K", 11, len(classes), 18, 30, member)
        assert shown.shape == frame.shape
        print("  vẽ overlay: ok")
    except Exception as exc:
        print(f"  LỖI   vẽ overlay: {exc}")
        ok_all = False

    try:
        before = next_index(root / "K", member)
        p1 = _save(frame, root / "K", member, before)
        after = next_index(root / "K", member)
        assert p1.is_file() and after == before + 1, (before, after)
        print(f"  ghi file và đánh số tiếp: ok ({p1.name} -> kế tiếp {after})")
    except Exception as exc:
        print(f"  LỖI   ghi file: {exc}")
        ok_all = False

    # Overlay trên hình tự tạo, để xem giao diện mà không dùng hình người dùng.
    try:
        demo = np.zeros((h, w, 3), dtype=np.uint8)
        demo[:] = (60, 60, 60)
        demo = draw_overlay(demo, "K", 11, len(classes), 18, 30, "<ten>")
        out = Path(cfg.paths.interim) / "capture_overlay_demo.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), demo)
        print(f"  ảnh mẫu giao diện: {out}")
    except Exception as exc:
        print(f"  LỖI   dựng ảnh mẫu: {exc}")
        ok_all = False

    if not keep:
        for cls in classes:
            d = root / cls
            if d.is_dir():
                for f in list(d.glob(f"{member}_*")):
                    f.unlink()
                if not any(d.iterdir()):
                    d.rmdir()
        print("  đã dọn file tạm")

    print("  => " + ("tất cả phần tự động đều chạy" if ok_all else "CÓ LỖI"))
    print("     còn lại cần người thật: bấm SPACE / c / n / p trong cửa sổ")
    return ok_all

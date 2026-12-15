"""Chọn ảnh và dự đoán bằng checkpoint đã lưu ngay trong notebook."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from IPython.display import Markdown, clear_output, display
from PIL import Image, ImageOps

from asl.data._common import IMAGE_EXTS
from asl.inference.predict import load_model_for_inference, predict_image


def show_demo(weights: Path, model_name: str, sample: Path,
              image_path: Path | None = None, crop_model_path: Path | None = None):
    """Tải mô hình một lần và tái sử dụng cho các ảnh được chọn."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes, input_size = load_model_for_inference(weights, device=device)
    cropper = None
    if crop_model_path is not None:
        from asl.inference.hand_crop import HandCropper
        cropper = HandCropper(crop_model_path)

    def predict_and_display(path: Path, filename: str | None = None):
        name = filename or path.name
        try:
            with Image.open(path) as image:
                preview = ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, ValueError) as error:
            print(f"Không đọc được ảnh {name}. Chọn ảnh JPG hoặc PNG. ({error})")
            return None

        if cropper is not None:
            hand, crop_info = cropper.crop(preview)
            if crop_info["status"] == "cropped":
                # PNG trung gian giữ pixel crop; predict_image resize/JPEG đúng một lần.
                with TemporaryDirectory() as directory:
                    cropped_path = Path(directory) / "hand.png"
                    hand.save(cropped_path)
                    prediction = predict_image(model, cropped_path, classes, input_size, device)
            else:
                prediction = predict_image(model, path, classes, input_size, device)
            print("Vùng tay:", crop_info["status"], crop_info["box"])
        else:
            prediction = predict_image(model, path, classes, input_size, device)
        preview.thumbnail((420, 420))
        print(f"{model_name} · epoch {model.info['epoch']} · {name}")
        display(preview)
        if cropper is not None and crop_info["status"] == "cropped":
            hand.thumbnail((300, 300))
            display(hand)
        print(f"Dự đoán {prediction['class']} · độ tin cậy {prediction['confidence']:.1%}")
        scores = [f"- **{label}** · {probability:.1%}" for label, probability in prediction["topk"]]
        display(Markdown("\n".join(scores)))
        return prediction

    if image_path is not None:
        return predict_and_display(image_path)

    try:
        from google.colab import files
    except ModuleNotFoundError:
        files = None
    if files is not None:
        uploaded = files.upload()
        if uploaded:
            return predict_and_display(Path(next(iter(uploaded))))
        return None

    import ipywidgets as widgets

    picker = widgets.FileUpload(accept="image/*", multiple=False, description="Chọn ảnh")
    example = widgets.Button(description="Ảnh mẫu", disabled=not sample.is_file())
    result = widgets.Output()

    def on_upload(change):
        if not change["new"]:
            return
        photo = change["new"][0]
        picker.value = ()  # Bỏ dữ liệu tải lên khỏi widget và cho phép chọn lại ảnh.
        name = Path(photo["name"]).name
        suffix = Path(name).suffix.lower()
        if suffix not in IMAGE_EXTS:
            suffix = ".png"
        with result, TemporaryDirectory() as directory:
            clear_output(wait=True)
            path = Path(directory) / f"upload{suffix}"
            path.write_bytes(photo["content"])
            predict_and_display(path, name)

    def on_example(_button):
        with result:
            clear_output(wait=True)
            predict_and_display(sample)

    picker.observe(on_upload, names="value")
    example.on_click(on_example)
    controls = widgets.VBox([widgets.HBox([picker, example]), result])
    display(controls)
    return controls

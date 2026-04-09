from PIL import Image


def resize_with_padding(img, target_size=(224, 224), background_color=(255, 255, 255)):
    target_w, target_h = target_size
    original_w, original_h = img.size

    scale = min(target_w / original_w, target_h / original_h)
    new_w = int(original_w * scale)
    new_h = int(original_h * scale)

    img = img.resize((new_w, new_h), Image.LANCZOS)

    new_img = Image.new("RGB", (target_w, target_h), background_color)

    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    new_img.paste(img, (paste_x, paste_y))

    return new_img


def preprocess_image(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert("RGB")
    img = resize_with_padding(img, target_size=target_size)
    return img
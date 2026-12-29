# simple_upscaler (Bản tối ưu cho Manga trên Google Colab)

Bản fork từ `thefirst632student/simple_upscaler`, đã được chỉnh sửa `upscale.py` để chạy ổn định và nhanh hơn với số lượng lớn ảnh manga (>1000 trang) trên Google Colab (T4 GPU, Python 3.13 / PyTorch 2.x).

## Các cải tiến so với bản gốc
- **FP16 an toàn cho PyTorch 2.x:** Thay `torch.set_default_tensor_type` (đã lỗi thời) bằng `torch.inference_mode()` kết hợp `torch.amp.autocast("cuda", dtype=torch.float16)` khi truyền cờ `-fp16`.
- **Tăng tốc lưu ảnh PNG:** Nén PNG mức nhẹ (`IMWRITE_PNG_COMPRESSION = 1`) và ghi file trên luồng nền (`ThreadPoolExecutor`) để GPU không phải dừng chờ CPU.
- **Chống sập tiến trình:** Kiểm tra ảnh hỏng (`img is None`), bọc lỗi độc lập từng ảnh (`try/except`), tự bỏ qua file ẩn và thư mục `__MACOSX`.
- **Sửa cờ `--reverse`:** Sắp xếp danh sách ảnh ổn định và hỗ trợ đảo ngược thứ tự đúng như tham số CLI.

## Lưu ý sử dụng
- Dùng kèm cờ `-fp16` trên GPU T4 để tăng tốc và giảm VRAM.
- Tương thích tốt với workflow hậu kỳ: **Upscale → Resize (ImageMagick 7) → Nén PNG (Pngquant)**.

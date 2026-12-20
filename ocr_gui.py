import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import cv2
import pytesseract
from PIL import Image, ImageTk
import numpy as np
import os


pytesseract.pytesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"



root = tk.Tk()
root.title("Smart OCR System")
root.geometry("1200x950")
root.configure(bg="#1e1e1e")

image_path = ""
original_img = None
processed_img = None

filters = {
    'gray': tk.BooleanVar(),
    'sharpen': tk.BooleanVar(),
    'blur': tk.BooleanVar(),
    'thresh': tk.BooleanVar(),
    'dilate': tk.BooleanVar(),
    'erode': tk.BooleanVar(),
    'clahe': tk.BooleanVar(),
    'bilateral': tk.BooleanVar(),
    'close': tk.BooleanVar()
}

filter_descriptions = {
    'gray': "Convert to grayscale",
    'sharpen': "Enhance edges to make text clearer",
    'blur': "Reduce noise by smoothing",
    'thresh': "Binarize using adaptive threshold",
    'dilate': "Expand white regions to bolden text",
    'erode': "Shrink white regions to reduce blobs",
    'clahe': "Improve local contrast adaptively",
    'bilateral': "Denoise while preserving edges",
    'close': "Connect broken letters and fill gaps"
}


canvas = tk.Canvas(root, bg="#1e1e1e", highlightthickness=0)
scrollbar = tk.Scrollbar(root, orient="vertical", command=canvas.yview)
scrollable_frame = tk.Frame(canvas, bg="#1e1e1e")
canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)
canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")
scrollable_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

def display_image(img, panel, is_gray=False):
    img_copy = img.copy()
    if is_gray:
        img_copy = cv2.cvtColor(img_copy, cv2.COLOR_GRAY2RGB)
    else:
        img_copy = cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_copy)
    img_pil = img_pil.resize((500, int(img_pil.height * (500 / img_pil.width))), Image.LANCZOS)
    imgtk = ImageTk.PhotoImage(img_pil)
    panel.configure(image=imgtk)
    panel.image = imgtk
    panel._base_img = img_pil
    panel._scale = 1.0

def enable_zoom(panel):
    def zoom(event):
        if not hasattr(panel, '_base_img'):
            return
        scale = 1.1 if event.delta > 0 else 0.9
        panel._scale *= scale
        new_w = int(panel._base_img.width * panel._scale)
        new_h = int(panel._base_img.height * panel._scale)
        img = panel._base_img.resize((new_w, new_h), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(img)
        panel.configure(image=imgtk)
        panel.image = imgtk
    panel.bind("<MouseWheel>", zoom)

def fit_to_screen():
    if original_img is not None:
        display_image(original_img, original_panel)
        enable_zoom(original_panel)
    if processed_img is not None:
        display_image(processed_img, processed_panel, is_gray=True)
        enable_zoom(processed_panel)

def browse_image():
    global image_path, original_img
    path = filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.jfif")])
    if path:
        image_path = path
        path_entry.delete(0, tk.END)
        path_entry.insert(0, path)
        original_img = cv2.imread(path)
        display_image(original_img, original_panel)
        enable_zoom(original_panel)

def apply_preprocessing(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if filters['sharpen'].get():
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        img = cv2.filter2D(img, -1, kernel)
    if filters['blur'].get():
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if filters['thresh'].get():
        img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 15, 10)
    if filters['dilate'].get():
        img = cv2.dilate(img, np.ones((2, 2), np.uint8), iterations=1)
    if filters['erode'].get():
        img = cv2.erode(img, np.ones((2, 2), np.uint8), iterations=1)
    if filters['clahe'].get():
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
    if filters['bilateral'].get():
        img = cv2.bilateralFilter(img, 9, 75, 75)
    if filters['close'].get():
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return img

def apply_filters_only():
    global processed_img
    if original_img is None:
        messagebox.showwarning("No Image", "Please load an image first.")
        return
    processed_img = apply_preprocessing(original_img.copy())
    display_image(processed_img, processed_panel, is_gray=True)
    enable_zoom(processed_panel)

def best_auto_enhance():
    for key in filters:
        filters[key].set(False)
    filters['gray'].set(True)
    filters['clahe'].set(True)
    filters['sharpen'].set(True)
    filters['thresh'].set(True)
    filters['close'].set(True)
    apply_filters_only()

def run_ocr():
    global processed_img
    if not image_path or not os.path.isfile(image_path):
        messagebox.showerror("Error", "Please load a valid image first.")
        return

 
    img_to_ocr = processed_img if processed_img is not None else original_img.copy()

    if img_to_ocr is None:
        messagebox.showerror("Error", "No image found to process.")
        return

   
    if len(img_to_ocr.shape) == 3:
        img_to_ocr = cv2.cvtColor(img_to_ocr, cv2.COLOR_BGR2GRAY)

    try:
        text = pytesseract.image_to_string(img_to_ocr)
    except Exception as e:
        messagebox.showerror("OCR Failed", f"An error occurred during OCR:\n{e}")
        return

   
    ocr_output.config(state="normal")
    ocr_output.delete("1.0", tk.END)
    ocr_output.insert(tk.END, text)
    ocr_output.config(state="disabled")

    try:
        name = os.path.splitext(os.path.basename(image_path))[0]
        os.makedirs("output_path", exist_ok=True)
        processed_name = f"output_path/processed_{name}.png"
        ocr_name = f"output_path/ocr_{name}.txt"

        cv2.imwrite(processed_name, img_to_ocr)
        with open(ocr_name, "w", encoding="utf-8") as f:
            f.write(text)

        messagebox.showinfo("Saved", f"Saved:\n✔ {processed_name}\n✔ {ocr_name}")
    except Exception as e:
        messagebox.showerror("Saving Error", f"Could not save outputs:\n{e}")

def save_processed_image():
    if processed_img is None or not image_path:
        messagebox.showerror("Error", "No processed image to save.")
        return
    os.makedirs("output_path", exist_ok=True)
    name = os.path.splitext(os.path.basename(image_path))[0]
    save_path = f"output_path/processed_{name}.png"
    cv2.imwrite(save_path, processed_img)
    messagebox.showinfo("Saved", f"Processed image autosaved to:\n{save_path}")

def reset_filters():
    for var in filters.values():
        var.set(False)
    if original_img is not None:
        display_image(original_img, original_panel)
        enable_zoom(original_panel)
    processed_panel.config(image='')
    ocr_output.config(state="normal")
    ocr_output.delete("1.0", tk.END)
    ocr_output.config(state="disabled")

# === GUI Layout ===
tk.Label(scrollable_frame, text="Smart OCR System", font=("Helvetica", 18, "bold"), fg="#4fc3f7", bg="#1e1e1e").pack(pady=10)

tk.Label(scrollable_frame, text="Select Image:", bg="#1e1e1e", fg="white").pack(anchor="w", padx=20)
path_entry = tk.Entry(scrollable_frame, width=100, bg="#2d2d2d", fg="white", insertbackground="white")
path_entry.pack(padx=20, pady=5)
tk.Button(scrollable_frame, text="Browse", command=browse_image, bg="#4fc3f7", fg="black").pack(padx=20, pady=5)

filter_frame = tk.LabelFrame(scrollable_frame, text="Preprocessing Filters", bg="#2d2d2d", fg="white", padx=10, pady=10)
filter_frame.pack(pady=15, fill="x", padx=20)

for i, (label, var) in enumerate(filters.items()):
    tk.Checkbutton(filter_frame, text=label.capitalize(), variable=var,
                   bg="#2d2d2d", fg="white", selectcolor="#1e1e1e").grid(row=i*2, column=0, sticky="w", padx=10)
    tk.Label(filter_frame, text=filter_descriptions[label], fg="gray", bg="#2d2d2d",
             font=("Arial", 8), justify="left").grid(row=i*2+1, column=0, sticky="w", padx=30, pady=(0, 5))

button_frame = tk.Frame(scrollable_frame, bg="#1e1e1e")
button_frame.pack(pady=10)
tk.Button(button_frame, text="Apply Filters", command=apply_filters_only, bg="#ff9800", fg="black").pack(side="left", padx=10)
tk.Button(button_frame, text="Run OCR & Save", command=run_ocr, bg="#81c784", fg="black").pack(side="left", padx=10)
tk.Button(button_frame, text="Save Processed Image", command=save_processed_image, bg="#4fc3f7", fg="black").pack(side="left", padx=10)
tk.Button(button_frame, text="Best Auto-Enhance", command=best_auto_enhance, bg="#9575cd", fg="white").pack(side="left", padx=10)
tk.Button(button_frame, text="Reset Filters", command=reset_filters, bg="#ef5350", fg="white").pack(side="left", padx=10)

img_frame = tk.Frame(scrollable_frame, bg="#1e1e1e")
img_frame.pack(pady=10)
original_panel = tk.Label(img_frame, bg="#1e1e1e")
original_panel.grid(row=0, column=0, padx=30)
tk.Label(img_frame, text="Original", bg="#1e1e1e", fg="white").grid(row=1, column=0)
processed_panel = tk.Label(img_frame, bg="#1e1e1e")
processed_panel.grid(row=0, column=1, padx=30)
tk.Label(img_frame, text="Processed", bg="#1e1e1e", fg="white").grid(row=1, column=1)

tk.Button(scrollable_frame, text="🔍 Fit Images to Screen", command=fit_to_screen, bg="#4fc3f7", fg="black").pack(pady=10)

tk.Label(scrollable_frame, text="📄 OCR Output", font=("Arial", 12, "bold"), bg="#1e1e1e", fg="white").pack()
ocr_output = scrolledtext.ScrolledText(scrollable_frame, height=12, width=140, wrap="none",
                                       bg="#2d2d2d", fg="white", insertbackground="white", font=("Courier", 10))
ocr_output.pack(padx=20, pady=10, fill="both", expand=True)
h_scroll = tk.Scrollbar(scrollable_frame, orient="horizontal", command=ocr_output.xview)
h_scroll.pack(fill="x", padx=20)
ocr_output.config(xscrollcommand=h_scroll.set)
ocr_output.config(state="disabled")

root.mainloop()

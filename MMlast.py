import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

class NutBoltClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem Klasifikasi Mur dan Baut")
        self.root.geometry("900x650")
        self.root.configure(bg="#f0f0f0")

        # --- Judul Header ---
        self.header = tk.Label(root, 
                               text="Sistem Klasifikasi Jenis Mur dan Baut\nBerbasis Rasio Aspek dan Circularity", 
                               font=("Helvetica", 16, "bold"), bg="#f0f0f0", fg="#333")
        self.header.pack(pady=20)

        # --- Frame Utama ---
        self.frame_main = tk.Frame(root, bg="#f0f0f0")
        self.frame_main.pack(expand=True, fill="both")

        # --- Panel Gambar (Kiri: Asli, Kanan: Hasil) ---
        self.panel_left = tk.Label(self.frame_main, text="Gambar Asli", bg="#ddd", width=40, height=20)
        self.panel_left.grid(row=0, column=0, padx=20, pady=10)
        
        self.panel_right = tk.Label(self.frame_main, text="Hasil Deteksi", bg="#ddd", width=40, height=20)
        self.panel_right.grid(row=0, column=1, padx=20, pady=10)

        # --- Label Hasil Data ---
        self.lbl_result = tk.Label(root, text="Hasil: Menunggu Input...", font=("Arial", 14), bg="#f0f0f0", fg="blue")
        self.lbl_result.pack(pady=10)
        
        self.lbl_metrics = tk.Label(root, text="", font=("Consolas", 11), bg="#f0f0f0")
        self.lbl_metrics.pack(pady=5)

        # --- Tombol ---
        self.btn_load = tk.Button(root, text="Pilih Gambar", command=self.load_image, 
                                  font=("Arial", 12), bg="#4CAF50", fg="white", padx=20, pady=5)
        self.btn_load.pack(pady=20)

        self.cv_image = None # Menyimpan gambar asli OpenCV

    def load_image(self):
        # Dialog pilih file
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")])
        if len(path) > 0:
            # Baca gambar dengan OpenCV
            self.cv_image = cv2.imread(path)
            
            # Konversi untuk ditampilkan di UI (BGR -> RGB)
            img_rgb = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2RGB)
            self.display_image(img_rgb, self.panel_left)
            
            # Jalankan Proses Klasifikasi
            self.process_and_classify()

    def display_image(self, img_array, panel):
        """Helper untuk menampilkan gambar array ke Label Tkinter"""
        img_pil = Image.fromarray(img_array)
        
        # Resize agar pas di panel (Thumbnail)
        img_pil.thumbnail((350, 350)) 
        
        img_tk = ImageTk.PhotoImage(img_pil)
        panel.configure(image=img_tk, text="")
        panel.image = img_tk # Keep reference agar tidak dihapus garbage collector

    def calculate_metrics(self, cnt):
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Aspect Ratio
        if h == 0: return 0, 0
        ar = float(w) / h
        
        # Circularity
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0: return 0, 0
        
        circ = (4 * np.pi * area) / (perimeter ** 2)
        return ar, circ

    def process_and_classify(self):
        if self.cv_image is None: return

        # 1. Preprocessing
        # Convert ke Grayscale
        gray = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2GRAY)
        
        # Blur sedikit untuk hilangkan noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Thresholding (Otsu method otomatis mencari ambang batas terbaik)
        # THRESH_BINARY_INV diasumsikan objek gelap di latar terang. 
        # Jika objek terang di latar gelap, hapus "_INV"
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 2. Temukan Kontur
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            messagebox.showwarning("Peringatan", "Objek tidak terdeteksi. Pastikan latar belakang kontras.")
            return

        # Ambil kontur terbesar (asumsi objek utama)
        c = max(contours, key=cv2.contourArea)
        
        # 3. Hitung Fitur
        ar, circ = self.calculate_metrics(c)
        
        # 4. Logika Aturan (Rule-Based)
        # Mur = Circularity tinggi (> 0.6)
        # Baut = Circularity rendah (memanjang)
        
        category = "TIDAK DIKETAHUI"
        color = (0, 0, 255) # Merah
        
        # Rule sederhana
        if circ > 0.6: 
            category = "MUR (Nut)"
            color = (0, 255, 0) # Hijau
        else:
            category = "BAUT (Bolt)"
            color = (0, 255, 255) # Kuning (BGR di OpenCV)
        
        # 5. Visualisasi Hasil pada Gambar
        output_img = self.cv_image.copy()
        x, y, w, h = cv2.boundingRect(c)
        
        # Gambar kotak
        cv2.rectangle(output_img, (x, y), (x+w, y+h), color, 3)
        
        # Gambar kontur
        cv2.drawContours(output_img, [c], -1, (255, 0, 0), 2)
        
        # Teks di gambar
        cv2.putText(output_img, category, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Update UI Labels
        self.lbl_result.config(text=f"Klasifikasi: {category}", fg="green" if category == "MUR (Nut)" else "#D4Af37")
        self.lbl_metrics.config(text=f"Circularity: {circ:.3f}  |  Aspect Ratio: {ar:.3f}")

        # Tampilkan di panel kanan
        output_img_rgb = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)
        self.display_image(output_img_rgb, self.panel_right)

if __name__ == "__main__":
    root = tk.Tk()
    app = NutBoltClassifierApp(root)
    root.mainloop()
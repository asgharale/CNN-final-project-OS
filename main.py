import tkinter as tk
from tkinter import ttk, messagebox
import threading
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from PIL import Image, ImageTk

x_train, y_train, x_test, y_test = None, None, None, None
model = None

mutex_data = threading.Semaphore(1)
mutex_result = threading.Semaphore(1)
sem_worker_done = threading.Semaphore(0)

current_index = 0
total_loss = 0.0
total_acc = 0.0
processed_batches = 0
BATCH_SIZE = 32

class WorkerThread(threading.Thread):
    def __init__(self, thread_id, log_func):
        super().__init__()
        self.thread_id = thread_id
        self.log_func = log_func

    def run(self):
        global current_index, total_loss, total_acc, processed_batches
        
        while True:
            mutex_data.acquire()
            if current_index >= len(x_train):
                mutex_data.release()
                break 
            
            start_idx = current_index
            end_idx = min(current_index + BATCH_SIZE, len(x_train))
            current_index = end_idx
            mutex_data.release()

            chunk_x = x_train[start_idx:end_idx]
            chunk_y = y_train[start_idx:end_idx]

            loss, acc = model.train_on_batch(chunk_x, chunk_y)

            mutex_result.acquire()
            total_loss += loss
            total_acc += acc
            processed_batches += 1
            mutex_result.release()

        sem_worker_done.release()

class OSProjectApp:
    def __init__(self, root):
        self.root = root
        self.root.title("پروژه پایانی سیستم عامل - شبکه عصبی MNIST")
        self.root.geometry("600x600")

        tk.Label(root, text="تعداد نخ‌های مورد نیاز برای اجرای لایه‌ها را وارد کنید:").pack(pady=10)
        self.thread_entry = tk.Entry(root)
        self.thread_entry.insert(0, "10")
        self.thread_entry.pack(pady=5)

        self.run_btn = tk.Button(root, text="شروع پردازش و آموزش", command=self.start_training_thread)
        self.run_btn.pack(pady=10)

        self.log_text = tk.Text(root, height=15, width=70, state=tk.DISABLED)
        self.log_text.pack(pady=10)

        self.image_label = tk.Label(root)
        self.image_label.pack(pady=10)
        self.result_label = tk.Label(root, text="", font=("Arial", 14, "bold"))
        self.result_label.pack(pady=5)

    def log(self, message):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)
        self.root.update_idletasks()

    def start_training_thread(self):
        num_threads_str = self.thread_entry.get()
        if not num_threads_str.isdigit() or int(num_threads_str) <= 0:
            messagebox.showerror("خطا", "لطفا یک عدد صحیح بزرگتر از صفر وارد کنید")
            return
        
        self.run_btn.config(state=tk.DISABLED)
        threading.Thread(target=self.train_and_test, args=(int(num_threads_str),), daemon=True).start()

    def train_and_test(self, num_threads):
        global x_train, y_train, x_test, y_test, model
        global current_index, total_loss, total_acc, processed_batches

        self.log("در حال بارگذاری مجموعه داده MNIST...")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        x_train, x_test = x_train / 255.0, x_test / 255.0

        self.log("ساخت مدل شبکه عصبی...")
        model = Sequential([
            Flatten(input_shape=(28, 28)),
            Dense(128, activation='relu'),
            Dense(10, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

        epochs = 3
        for epoch in range(epochs):
            self.log(f"\n--- Epoch {epoch+1}/{epochs} ---")
            
            current_index = 0
            total_loss = 0.0
            total_acc = 0.0
            processed_batches = 0

            self.log(f"ایجاد {num_threads} نخ برای پردازش داده‌ها...")
            threads = []
            for i in range(num_threads):
                worker = WorkerThread(i, self.log)
                worker.start()
                threads.append(worker)

            for _ in range(num_threads):
                sem_worker_done.acquire()

            avg_loss = total_loss / processed_batches if processed_batches > 0 else 0
            avg_acc = total_acc / processed_batches if processed_batches > 0 else 0
            self.log(f"پایان Epoch {epoch+1} | میانگین Loss: {avg_loss:.4f} | میانگین Accuracy: {avg_acc:.4f}")

        self.log("\nآموزش پایان یافت. در حال تست یک نمونه تصادفی...")
        self.test_random_case()
        self.run_btn.config(state=tk.NORMAL)

    def test_random_case(self):
        idx = random.randint(0, len(x_test) - 1)
        test_image = x_test[idx]
        true_label = y_test[idx]

        prediction = model.predict(np.expand_dims(test_image, axis=0))
        predicted_digit = np.argmax(prediction)

        self.result_label.config(text=f"مقدار واقعی: {true_label}  |  مقدار تشخیص داده شده توسط شبکه: {predicted_digit}")

        img = Image.fromarray((test_image * 255).astype(np.uint8))
        img = img.resize((140, 140), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img)
        
        self.image_label.config(image=img_tk)
        self.image_label.image = img_tk

if __name__ == "__main__":
    root = tk.Tk()
    app = OSProjectApp(root)
    root.mainloop()
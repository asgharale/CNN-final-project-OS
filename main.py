import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tkinter as tk
from tkinter import messagebox
import threading
import random
import queue
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from PIL import Image, ImageTk

x_train, y_train, x_test, y_test = None, None, None, None
model = None

mutex_data = threading.Lock()
mutex_result = threading.Lock()
sem_worker_done = threading.Semaphore(0)

current_index = 0
total_loss = 0.0
total_acc = 0.0
processed_batches = 0
processed_records = 0
BATCH_SIZE = 32
EPOCHS = 5

auto_mode = False
manual_proceed = threading.Event()
is_training_active = False

class WorkerThread(threading.Thread):
    def __init__(self, thread_id):
        super().__init__()
        self.thread_id = thread_id

    def run(self):
        global current_index, total_loss, total_acc, processed_batches, processed_records
        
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

            metrics = model.train_on_batch(chunk_x, chunk_y)
            loss = metrics[0]
            acc = float(metrics[1]) if len(metrics) > 1 else 0.0

            mutex_result.acquire()
            total_loss += loss
            total_acc += acc
            processed_batches += 1
            processed_records = min(processed_batches * BATCH_SIZE, len(x_train))
            mutex_result.release()

        sem_worker_done.release()

class OSProjectApp:
    def __init__(self, root):
        self.root = root
        self.root.title("پروژه سیستم عامل - MNIST (5 Epochs)")
        self.root.geometry("450x600")

        self.log_queue = queue.Queue()

        tk.Label(root, text="تعداد نخ‌ها (Threads) - مثلا 12:").pack(pady=5)
        self.thread_entry = tk.Entry(root)
        self.thread_entry.insert(0, "12")
        self.thread_entry.pack(pady=5)

        self.manual_btn = tk.Button(root, text="پردازش دستی (قدم به قدم)", command=self.on_manual_click, bg="lightblue")
        self.manual_btn.pack(pady=5, fill=tk.X, padx=50)
        
        self.auto_btn = tk.Button(root, text="پردازش خودکار (هر ۵ ایپاک پشت سر هم)", command=self.on_auto_click, bg="lightgreen")
        self.auto_btn.pack(pady=5, fill=tk.X, padx=50)

        self.progress_label = tk.Label(root, text="Processed: 0 / 60000", font=("Arial", 11, "bold"), fg="blue")
        self.progress_label.pack(pady=5)

        self.log_text = tk.Text(root, height=10, width=50, state=tk.DISABLED)
        self.log_text.pack(pady=5)

        self.result_label = tk.Label(root, text="", font=("Arial", 12, "bold"))
        self.result_label.pack(pady=5)

        self.image_label = tk.Label(root)
        self.image_label.pack(pady=5)

        self.process_log_queue()
        self.update_progress_ui()

    def log(self, message):
        self.log_queue.put(message)

    def process_log_queue(self):
        while not self.log_queue.empty():
            msg = self.log_queue.get()
            self.log_text.config(state=tk.NORMAL)
            self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
            self.log_text.config(state=tk.DISABLED)
        self.root.after(200, self.process_log_queue)

    def update_progress_ui(self):
        global processed_records
        self.progress_label.config(text=f"Processed: {processed_records} / 60000")
        self.root.after(500, self.update_progress_ui)

    def on_manual_click(self):
        global auto_mode
        auto_mode = False
        manual_proceed.set()
        
        if not is_training_active:
            self.start_training_thread()

    def on_auto_click(self):
        global auto_mode
        auto_mode = True
        manual_proceed.set()
        
        if not is_training_active:
            self.start_training_thread()

    def start_training_thread(self):
        global is_training_active
        num_threads_str = self.thread_entry.get()
        if not num_threads_str.isdigit() or int(num_threads_str) <= 0:
            messagebox.showerror("Error", "Please enter a valid positive integer.")
            return
        
        is_training_active = True
        self.manual_btn.config(state=tk.DISABLED)
        self.auto_btn.config(state=tk.DISABLED)
        
        threading.Thread(target=self.train_and_test, args=(int(num_threads_str),), daemon=True).start()

    def train_and_test(self, num_threads):
        global x_train, y_train, x_test, y_test, model
        global current_index, total_loss, total_acc, processed_batches, processed_records, is_training_active

        self.log("Loading MNIST Dataset...")
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        x_train, x_test = x_train / 255.0, x_test / 255.0

        self.log("Building Neural Network Model...")
        model = Sequential([
            tf.keras.Input(shape=(28, 28)),
            Flatten(),
            Dense(128, activation='relu'),
            Dense(10, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

        for epoch in range(EPOCHS):
            self.log(f"\n=== Epoch {epoch+1}/{EPOCHS} Started ===")
            current_index = 0
            total_loss = 0.0
            total_acc = 0.0
            processed_batches = 0
            processed_records = 0

            threads = []
            for i in range(num_threads):
                worker = WorkerThread(i)
                worker.start()
                threads.append(worker)

            self.log(f"Waiting for {num_threads} threads to process data...")
            for _ in range(num_threads):
                sem_worker_done.acquire()

            avg_loss = total_loss / processed_batches
            avg_acc = min(total_acc / processed_batches, 1.0)
            self.log(f"Epoch {epoch+1} Finished | Loss: {avg_loss:.4f} | Acc: {avg_acc:.4f}")

            if epoch < EPOCHS - 1:
                if not auto_mode:
                    self.log(">> پردازش دستی: برای ایپاک بعدی دوباره دکمه را بزنید.")
                    self.manual_btn.config(state=tk.NORMAL)
                    self.auto_btn.config(state=tk.NORMAL)
                    manual_proceed.clear()
                    manual_proceed.wait() # توقف کامل تا زمانی که کاربر دکمه بزند
                    self.manual_btn.config(state=tk.DISABLED)
                    self.auto_btn.config(state=tk.DISABLED)
                else:
                    self.log(">> پردازش خودکار: در حال شروع ایپاک بعدی...")

        self.log("\nTraining Fully Completed! Testing random sample...")
        self.test_random_case()
        
        is_training_active = False
        self.manual_btn.config(state=tk.NORMAL, text="ادامه پردازش")
        self.auto_btn.config(state=tk.NORMAL, text="پردازش خودکار")

    def test_random_case(self):
        idx = random.randint(0, len(x_test) - 1)
        test_image = x_test[idx]
        true_label = y_test[idx]

        prediction = model.predict(np.expand_dims(test_image, axis=0), verbose=0)
        predicted_digit = np.argmax(prediction)

        self.result_label.config(text=f"Predicted: {predicted_digit} (Actual: {true_label})")

        img = Image.fromarray((test_image * 255).astype(np.uint8))
        img = img.resize((140, 140), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img)
        
        self.image_label.config(image=img_tk)
        self.image_label.image = img_tk

if __name__ == "__main__":
    root = tk.Tk()
    app = OSProjectApp(root)
    root.mainloop()
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib
import time
import requests

# 폰트 설정
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False


# SIMULATION 모드 : 1초마다 랜덤 온도/습도 생성
# CSV모드 : CSV 를 한 줄씩 읽어 반환
class SimpleSensor:
    def __init__(self):
        self.mode = "SIMULATION" 
        self.index = 0
        self.now = datetime.now().replace(microsecond=0)

        # 온도/습도 평균 표준편차 설정
        self.temp_mean, self.temp_std = 25, 2
        self.hum_mean, self.hum_std = 60, 5

        # CSV 파일 지정
        self.csv_data = self._load_csv("온도습도센서_샘플데이터.csv")

    # CSV 폴더 경로 지정
    def _load_csv(self, filename):
        path = os.path.join(os.path.expanduser("~"), "Downloads", filename)
        if not os.path.exists(path):
            return None

        df = pd.read_csv(path, encoding="cp949")
        df.columns = ["시간", "온도", "습도"] 
        df["시간"] = pd.to_datetime(df["시간"])  # 문자열 -> datetime
        return df

    # 모드 전환
    def set_mode(self, mode):
        if mode == "CSV" and self.csv_data is not None:
            self.mode = "CSV"
        else:
            self.mode = "SIMULATION"

    # SIMULATION / CSV 데이터 가져오기
    def get_data(self):
        if self.mode == "SIMULATION":
            self.now += timedelta(seconds=1)  # 1초 설정
            temp = np.random.normal(self.temp_mean, self.temp_std)  # 평균, 표준편차 기반 랜덤 생성
            hum = np.random.normal(self.hum_mean, self.hum_std)
            return (
                self.now.strftime("%H:%M:%S"),
                round(temp, 2),
                round(hum, 2)
            )
        else:  # CSV 모드
            row = self.csv_data.iloc[self.index]
            self.index = (self.index + 1) % len(self.csv_data)  # 다음 줄 이동, 끝나면 순환
            return (
                row["시간"].strftime("%H:%M:%S"),
                round(float(row["온도"]), 2),
                round(float(row["습도"]), 2)
            )


# ---------------------- GUI ----------------------
class SensorMonitorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("센서 모니터링 GUI 시스템")
        self.root.geometry("1000x700")

        self.running = False
        self.data = pd.DataFrame(columns=["시간", "온도", "습도", "미세먼지(PM10)", "초미세먼지(PM2.5)"])
        self.sensor = SimpleSensor()

        self.max_temp = tk.DoubleVar(value=28.0)
        self.min_temp = tk.DoubleVar(value=20.0)
        self.max_hum = tk.DoubleVar(value=70.0)
        self.min_hum = tk.DoubleVar(value=40.0)
        self.mode_var = tk.StringVar(value="SIMULATION")

        # 공기질 api 관련 상태변수
        self.api_enabled = tk.BooleanVar(value=False)
        self.pm10 = None
        self.pm25 = None
        self.last_api_time = 0
        self.api_interval = 60 # 1분에 한 번씩 호출

        self.fig = None
        self.ax = None
        self.canvas = None

        self.create_widgets()

    # ---------------------- GUI 구성 ----------------------
    def create_widgets(self):
        frame = ttk.LabelFrame(self.root, text="임계값 및 설정")
        frame.pack(fill="x", padx=10, pady=10)

        ttk.Label(frame, text="최대 온도").grid(row=0, column=0)
        ttk.Entry(frame, textvariable=self.max_temp, width=10).grid(row=0, column=1)

        ttk.Label(frame, text="최소 온도").grid(row=0, column=2)
        ttk.Entry(frame, textvariable=self.min_temp, width=10).grid(row=0, column=3)

        ttk.Label(frame, text="최대 습도").grid(row=0, column=4)
        ttk.Entry(frame, textvariable=self.max_hum, width=10).grid(row=0, column=5)

        ttk.Label(frame, text="최소 습도").grid(row=0, column=6)
        ttk.Entry(frame, textvariable=self.min_hum, width=10).grid(row=0, column=7)

        ttk.Label(frame, text="모드 선택").grid(row=1, column=0, pady=5)
        combo = ttk.Combobox(frame, textvariable=self.mode_var, values=["SIMULATION", "CSV"], width=15)
        combo.grid(row=1, column=1)
        combo.bind("<<ComboboxSelected>>", self.change_mode)

        ttk.Button(frame, text="시작", command=self.start).grid(row=1, column=3)
        ttk.Button(frame, text="중지", command=self.stop).grid(row=1, column=4)
        ttk.Button(frame, text="리셋", command=self.reset).grid(row=1, column=5)

        # 공기질 API 사용 여부 체크박스
        ttk.Checkbutton(frame, text="공기질(API)사용", variable=self.api_enabled).grid(row=1, column=6, padx=5)

        self.status_label = ttk.Label(self.root, text="현재 상태: 대기", anchor="w")
        self.status_label.pack(fill="x", padx=10, pady=(5, 0))

        self.data_label = ttk.Label(
            self.root,
            text="--:--:-- | 온도: --℃ / 습도: --% | 미세먼지(PM10): -- / 초미세먼지(PM2.5): --", 
            anchor="w"
        )
        self.data_label.pack(fill="x", padx=10, pady=(0, 5))

        graph_frame = ttk.LabelFrame(self.root, text="실시간 온도/습도 그래프")
        graph_frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("실시간 온도/습도")
        self.ax.set_xlabel("시간(최근)")
        self.ax.set_ylabel("값")

        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # 임계값 체크 
    def check_threshold(self, temp, hum):
        msg = ""

        if temp > self.max_temp.get():
            msg += f"온도 높음 ({temp:.2f}℃)\n"
        if temp < self.min_temp.get():
            msg += f"온도 낮음 ({temp:.2f}℃)\n"
        if hum > self.max_hum.get():
            msg += f"습도 높음 ({hum:.2f}%)\n"
        if hum < self.min_hum.get():
            msg += f"습도 낮음 ({hum:.2f}%)\n"

        if msg:
            messagebox.showwarning("경고", msg)
            
    def update_graph(self):
        if self.data.empty:
            return

        tail = self.data.tail(60)   # 최근 60개만 표시
        xs = range(len(tail))

        self.ax.clear()
        self.ax.plot(xs, tail["온도"], label="온도(℃)", color="red")
        self.ax.plot(xs, tail["습도"], label="습도(%)", color="blue")

        self.ax.set_title("실시간 온도/습도")
        self.ax.set_xlabel("시간(최근)")
        self.ax.set_ylabel("값")
        self.ax.legend(loc="upper left")

        step = max(1, len(tail) // 5)
        self.ax.set_xticks(list(xs)[::step])
        self.ax.set_xticklabels(tail["시간"].iloc[::step], rotation=45, ha="right")

        self.canvas.draw()

    # 공기질 API 불러오기
    def fetch_air_quality(self):

        API_KEY = "f8efcdaa750fe9f9a755274ecfbc054d"
        # 구미 대략적인 위도/경도 
        LAT = 36.12
        LON = 128.34

        url = (
            f"https://api.openweathermap.org/data/2.5/air_pollution"
            f"?lat={LAT}&lon={LON}&appid={API_KEY}"
        )

        try:
            resp = requests.get(url, timeout=5)
            resp.raise_for_status()
            data = resp.json()
            comp = data["list"][0]["components"]

            self.pm10 = float(comp.get("pm10", 0.0))
            self.pm25 = float(comp.get("pm2_5", 0.0))
            self.last_api_time = time.time()
            print("공기질 API 업데이트:", self.pm10, self.pm25)

        except Exception as e:
            print("공기질 API 에러:", e)

    # 센서 루프 
    def sensor_loop(self):
        if self.running:
            t, temp, hum = self.sensor.get_data()

            # 공기질 API 호출 
            if self.api_enabled.get():
                now = time.time()
                if now - self.last_api_time > self.api_interval:
                    self.fetch_air_quality()

            # 공기질 값 표시용
            pm10_str = f"{self.pm10:.1f}" if self.pm10 is not None else "--"
            pm25_str = f"{self.pm25:.1f}" if self.pm25 is not None else "--"

            self.data.loc[len(self.data)] = {
                "시간": t,
                "온도": temp,
                "습도": hum,
                "미세먼지(PM10)": self.pm10,
                "초미세먼지(PM2.5)": self.pm25,
            }

            self.data_label.config(
                text=(
                    f"{t} | 온도: {temp:.2f}℃ / 습도: {hum:.2f}%"
                    f" | 미세먼지(PM10): {pm10_str} / 초미세먼지(PM2.5): {pm25_str}"
                )
            )

            # 임계값 체크 + 그래프 갱신
            self.check_threshold(temp, hum)
            self.update_graph()

            self.root.after(1000, self.sensor_loop)

    # 시작, 중지, 리셋 버튼 
    def start(self):
        if not self.running:
            self.running = True
            self.status_label.config(text="현재 상태: 측정 중...")
            self.sensor_loop()

    def stop(self):
        self.running = False
        self.status_label.config(text="현재 상태: 중지됨")

    def reset(self):
        self.data = pd.DataFrame(columns=["시간", "온도", "습도", "미세먼지(PM10)", "초미세먼지(PM2.5)"])
        self.data_label.config(
            text="--:--:-- | 온도: --℃ / 습도: --% | 미세먼지(PM10): -- / 초미세먼지(PM2.5): --"
        )
        self.status_label.config(text="현재 상태: 리셋 완료")

        # 센서 내부 상태 초기화
        self.sensor.index = 0
        self.sensor.now = datetime.now().replace(microsecond=0)

        # 공기질 상태 초기화
        self.pm10 = None
        self.pm25 = None
        self.last_api_time = 0

        # 그래프 초기화
        if self.ax is not None:
            self.ax.clear()
            self.ax.set_title("실시간 온도/습도")
            self.ax.set_xlabel("시간(최근)")
            self.ax.set_ylabel("값")
        if self.canvas is not None:
            self.canvas.draw()

    def change_mode(self, event):
        mode = self.mode_var.get()
        self.sensor.set_mode(mode)
        messagebox.showinfo("모드 변경", f"센서 모드가 {mode}로 변경되었습니다.")
        
if __name__ == "__main__":
    root = tk.Tk()
    app = SensorMonitorGUI(root)
    root.mainloop()

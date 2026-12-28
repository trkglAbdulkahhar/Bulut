# IoV-MEC Safe & Carbon-Aware DRL Kaynak Zamanlama Platformu

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Double%20DQN-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Microservices-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker Compose](https://img.shields.io/badge/Docker%20Compose-7%20Containers-2496ed.svg)](https://docs.docker.com/compose/)
[![Redis](https://img.shields.io/badge/Redis-7%20LRU%20Cache-dc382d.svg)](https://redis.io/)

**Bulut Bilişim** dersi kapsamında, Ismail vd. (2025) *"A survey on resource scheduling approaches in multi-access edge computing environment: a deep reinforcement learning study"* (*Cluster Computing*, Springer Nature) derlemesindeki araştırma açıklarını somut bir hibrit sisteme dönüştüren **Derin Pekiştirmeli Öğrenme (DRL) tabanlı IoV-MEC kaynak zamanlama platformu**.

---

## 1. Proje Özeti ve Motivasyon

Ismail vd. (2025) derlemesi üzerine hazırlanan vize ödevinde literatürdeki 97 çalışma incelenmiş ve üç kritik araştırma boşluğu tespit edilmiştir:

1. **Simülasyon–Gerçeklik Boşluğu:** İncelenen çalışmaların neredeyse tamamı yalnızca soyut Python simülasyonlarına dayanmakta, gerçek konteyner/önbellek test yataklarında doğrulanmamaktadır.
2. **Güvenli Pekiştirmeli Öğrenme (Safe-RL / SLA) Eksikliği:** Standart DRL ajanları keşif aşamasında veya ani trafik patlamalarında son teslim süresi (deadline) ihlallerine yol açabilmektedir.
3. **Karbon Farkındalığı ($g\text{CO}_2$) Eksikliği:** Mevcut yaklaşımlar gecikme ve enerjiye odaklanırken düğümlerin karbon yoğunluğunu ve yenilenebilir enerji farkındalığını göz ardı etmektedir.

Bu proje, söz konusu üç açığı tek bir **2 Katmanlı Hibrit Mimari** ile kapatır:
- **Katman 1 (`sim/`):** Tekrarlanabilir (`seed=42`) Gymnasium + PyTorch simülasyonu, **Safe-RL Action Masking** kalkanı, **karbon farkında çok amaçlı ödül fonksiyonu** ve CPU üzerinde hızlı eğitilen **Double DQN** kıyaslama paketi.
- **Katman 2 (`cluster/` & `dashboard/`):** Eğitilen `.pt` ağırlıklarını doğrudan yükleyen **7 konteynerli Docker Compose kümesi** (3 heterojen FastAPI Edge/RSU, 1 Cloud, 1 Redis 7 LRU önbellek, 1 DRL Scheduler, 1 IoV Workload Generator) ve canlı 2D araç koridoru + kıyaslama grafikleri sunan **Web Dashboard**.

---

## 2. Sistem Mimarisi ve MDP Özeti

Ayrıntılı matematiksel formülasyon için [ARCHITECTURE.md](ARCHITECTURE.md) dosyasına bakabilirsiniz.

```text
[Katman 1: Nesne / Araçlar (12 IoV Aracı)]
        │  Kablosuz V2I + Hareketlilik (1500m Koridor)
        ▼
[Katman 2: Kenar / 3 Heterojen RSU + Redis LRU Önbellek]
   ├── RSU-1 (edge-1, x=250m)  :  8 GHz | Kapasite: 6 |  60 gCO₂/kWh (Güneş / Yeşil)
   ├── RSU-2 (edge-2, x=750m)  : 14 GHz | Kapasite: 8 | 220 gCO₂/kWh (Yüksek CPU / Hibrit)
   └── RSU-3 (edge-3, x=1250m) :  6 GHz | Kapasite: 4 | 380 gCO₂/kWh (Standart Şebeke)
        │  RSU'lar Arası Durumlu Servis Göçü & Çekirdek Omurga
        ▼
[Katman 3: Uzak Bulut (cloud)]
   └── Cloud Node              : 40 GHz | Base RTT: 60ms | 450 gCO₂/kWh
```

- **Durum Uzayı ($\mathcal{S} \subset [0, 1]^{22}$):** Araç konumu/hızı (2), 3 RSU kablosuz kanal kazancı (3), mevcut servis çapası `prev_rsu` one-hot (3), görev veri boyutu/CPU/deadline/Zipf popülerliği (4), 3 RSU için `[kuyruk, cache hit, karbon]` (9) ve bulut kuyruğu (1). Hem `sim/` hem `cluster/scheduler` aynı 22 boyutlu vektörü üretir.
- **Eylem Uzayı ($|\mathcal{A}| = 8$):** `0`: Yerel, `1–3`: RSU 1–3 (önbelleğe yazmadan), `4–6`: RSU 1–3 (LRU önbellekleme ile), `7`: Uzak Bulut. Aracın önceki RSU çapası değiştiğinde durumlu servis göçü maliyeti otomatik tetiklenir.
- **Karbon Farkında Çok Amaçlı Ödül:** `clip(0, 3.0)` ile sınırlandırılmış ve gerçekçi kalibre edilmiş ($E_{\text{ref}}=8\text{ J},\; G_{\text{ref}}=0.6\text{ mgCO}_2$) gecikme ($w_L=0.40$), enerji ($w_E=0.20$), karbon ($w_C=0.25$) ve göç ($w_M=0.15$) maliyetleri + önbellek isabet bonusu ($+0.15$) − SLA ihlal cezası ($-2.0$).
- **Safe-RL / SLA Koruma Katmanı (`SafeSLAShield`):** Analitik tamamlanma süresi $\hat{T}(s_t, a) \le 0.95 \cdot \delta_{\max}$ ve kuyruk eşiği ($q < 0.92$) koşullarını sağlamayan eylemleri maskeler; aşırı yoğunlukta en düşük gecikmeli acil durum eylemini seçer.

---

## 3. Faz 3 Deney Sonuçları (6 Yöntem Kıyaslaması)

Tüm DRL modelleri **GPU gerektirmeden CPU üzerinde** 350 episode (`seed=42`) ile eğitilmiş ve 6 yöntem **15 ayrı held-out test episode'u** (6.000 görev) üzerinde değerlendirilmiştir:

| Politika | Ort. Ödül | Ort. Gecikme (ms) | p99 Gecikme (ms) | Ort. Enerji (J) | Ort. Karbon ($\text{mgCO}_2$) | Ep. Toplam ($\text{gCO}_2$) | SLA İhlali (%) | Kalkan (%) | Cache Hit (%) | Göç (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Local-Only** | `-2.817` | `407.56` | `796.45` | `1.834` | `0.061` | `0.024` | `74.53%` | `0.00%` | `0.00%` | `0.00%` |
| **Nearest Edge** | `-1.075` | `136.43` | `560.86` | `5.910` | `0.389` | `0.155` | `23.42%` | `0.00%` | `49.05%` | `4.08%` |
| **Round-Robin** | `-1.184` | `139.73` | `441.28` | `6.877` | `0.467` | `0.187` | `22.45%` | `0.00%` | `49.63%` | `67.60%` |
| **Greedy (Latency)** | `-0.293` | `54.89` | `123.90` | `4.841` | `0.347` | `0.139` | `0.08%` | `0.00%` | `61.45%` | `1.98%` |
| **Double DQN (Standard)** | `-0.241` | `63.15` | `154.04` | `3.975` | `0.231` | `0.092` | `0.22%` | `0.00%` | `69.77%` | `10.57%` |
| **Safe Carbon-Aware DDQN** | **`-0.230`** | `64.70` | `169.14` | **`3.842`** | **`0.204`** | **`0.082`** | **`0.03%`** | `6.83%` | **`74.85%`** | `19.87%` |

### Temel Bulgular
- **%41.2 Karbon Tasarrufu:** Önerilen **Safe Carbon-Aware DDQN**, güçlü `Greedy (Latency)` baseline'ına kıyasla görev başı karbon salımını `0.347`'den **`0.204 mgCO₂`**'ye düşürürken toplam ödülde de açık ara liderdir (`-0.230` vs `-0.293`).
- **%0.03 SLA İhlali:** Safe-RL Action Masking kalkanı, hem eğitim sırasındaki keşif ihlallerini ortadan kaldırmış hem de testte tüm 6 yöntem içindeki en düşük SLA ihlalini sağlamıştır (6.000 görevde yalnızca 2 ihlal).
- **Seçici Önbellekleme (%74.85 Hit Rate):** Popüler Zipf içeriklerini önbelleğe alıp nadir içeriklerde önbelleği atlayarak `Greedy`'ye kıyasla **+13.4 puan**, `Nearest Edge`'e kıyasla **+25.8 puan** daha yüksek önbellek isabet oranı elde etmiştir.

### Deney Grafikleri

#### Eğitim Yakınsaması ve Safe-RL SLA Koruması
![Eğitim Eğrileri](results/plots/01_training_curves.png)

#### Gecikme (Ortalama / p99) ve SLA İhlal Oranı
![Gecikme ve SLA](results/plots/02_latency_and_sla.png)

#### Karbon Salımı, Enerji Tüketimi ve Hedef Düğüm Dağılımı
![Karbon ve Enerji](results/plots/03_carbon_and_energy.png)

#### Toplam Ödül, Önbellek İsabeti ve Servis Göç Oranı
![Ödül, Önbellek ve Göç](results/plots/04_reward_cache_migration.png)

#### Gecikme – Karbon Pareto Dengesi
![Pareto Dengesi](results/plots/05_pareto_latency_carbon.png)

---

## 4. Canlı Docker Konteyner Kümesi Doğrulaması (Katman 2)

Ağ ve göç gecikmeleri işletim sistemi/yetki bağımlılığı (`tc` / `NET_ADMIN`) olmadan doğrudan FastAPI servis katmanında simüle edilmektedir. Böylece küme Windows, macOS ve Linux üzerinde tek komutla ayağa kalkar.

- **7 Servis:** `redis` (`redis:7-alpine`), `edge-1` (`8001`), `edge-2` (`8002`), `edge-3` (`8003`), `cloud` (`8004`), `scheduler` (`8080 -> 8000`), `workload-gen`.
- **Gerçek Redis 7 LRU Önbelleği:** `ZADD`/`ZSCORE`/`ZREMRANGEBYRANK` ile RSU başına gerçek zamanlı LRU önbellekleme (`cache_backend: "redis"`).
- **Örnek Canlı Doğrulama Ölçümü (`Safe Carbon-Aware DDQN`):** `lat=50.24 ms`, **`SLA=%100.0`**, `CO₂=0.281 mg`, `cache_hit=%45.0` (ısınma fazında).
- **Web Dashboard (`http://localhost:8080`):** Canlı 2D IoV koridoru haritası, anlık politika değiştirme, Safe-RL Shield aç/kapa, **Trafik Patlaması (Burst)** modu ve Faz 3 kıyaslama sekmesi.

### Canlı Web Dashboard Ekran Görüntüleri

#### Canlı IoV Koridoru — Safe Carbon-Aware DDQN (Normal Trafik, Gerçek Redis)
![Canlı Dashboard - Normal Trafik](docs/screenshots/dashboard_live.png)

#### Canlı IoV Koridoru — Trafik Patlaması (Burst) Modu ve Safe-RL Kalkanı
![Canlı Dashboard - Burst Trafik](docs/screenshots/dashboard_burst.png)

#### Faz 3 Simülasyon Kıyaslama Tablosu ve Grafik Galerisi (Sekme 2)
![Dashboard - Faz 3 Kıyaslama](docs/screenshots/dashboard_benchmark.png)

---

## 5. Hızlı Başlangıç

### Tek Tıkla Başlatma (Önerilen)
Scriptler Docker çalışıyorsa 7 konteynerli Docker Compose kümesini, Docker yoksa yerel Python mikroservis kümesini otomatik başlatır ve tarayıcıda Dashboard'ı açar.

- **Windows:**
  ```bat
  start.bat
  ```
- **Linux / macOS:**
  ```bash
  chmod +x start.sh
  ./start.sh
  ```
- Farklı bir port kullanmak için `SCHEDULER_PORT` ortam değişkenini ayarlayabilirsiniz (varsayılan: `8080`).

### Manuel Docker Compose
```bash
# Tüm 7 konteyneri derle ve başlat
docker compose up --build -d

# Sağlık durumunu kontrol et
docker compose ps

# Web Dashboard: http://localhost:8080
# Kümeyi durdurmak için:
docker compose down
```

### Yerel Python Modu (Docker Olmadan)
```bash
pip install -r sim/requirements.txt
pip install fastapi uvicorn httpx websockets
python -m cluster.run_local_cluster
# Web Dashboard: http://127.0.0.1:8080
```

### Faz 2 & Faz 3 Deneylerini Yeniden Üretme
```bash
# 1. Ortam birim testleri ve 4 baseline doğrulaması
python -m sim.experiments.test_phase2
python -m sim.experiments.validate_baselines

# 2. Standard ve Safe Carbon-Aware Double DQN eğitimi + 6 yöntem kıyaslaması (CPU)
python -m sim.experiments.train_and_eval --episodes 350 --test-episodes 15 --seed 42 --device cpu

# 3. 5 rapor grafiğini yeniden üretme
python -m sim.experiments.plot_results
```

---

## 6. Klasör Yapısı

```text
bulut/
├── ARCHITECTURE.md                  # Teknik mimari ve MDP formülasyonu
├── README.md                        # Proje dokümantasyonu ve deney özeti
├── docker-compose.yml               # 7 servisli canlı IoV-MEC kümesi (Varsayılan port: 8080)
├── start.bat / start.sh             # Tek tıkla başlatma (Docker + yerel otomatik geçiş)
├── sim/                             # Katman 1: Simülasyon, Baseline'lar ve Double DQN
│   ├── envs/                        # config.py, physics.py, iov_mec_env.py
│   ├── agents/                      # safe_shield.py, baselines.py, double_dqn.py
│   └── experiments/                 # validate_baselines.py, train_and_eval.py, plot_results.py
├── cluster/                         # Katman 2: FastAPI mikroservisleri ve Dockerfiles
│   ├── edge_node/                   # Heterojen RSU/Edge düğüm servisi (3 örnek)
│   ├── cloud_node/                  # Uzak Bulut düğüm servisi
│   ├── scheduler/                   # DRL Scheduler (.pt + Safe-RL + Redis LRU + WebSocket)
│   ├── workload_gen/                # 12 araçlı canlı IoV hareketlilik ve görev üreticisi
│   ├── run_local_cluster.py         # Docker olmadan 6 mikroservisi yerel başlatma
│   └── verify_cluster_e2e.py        # Uçtan uca HTTP + WebSocket doğrulama testi
├── dashboard/                       # Canlı IoV haritası ve kıyaslama Web arayüzü
├── docs/
│   └── screenshots/                 # Canlı Dashboard ekran görüntüleri (1440×900)
└── results/                         # Tekrarlanabilir deney çıktıları
    ├── models/                      # safe_ddqn.pt, std_ddqn.pt, model_config.json
    ├── metrics/                     # benchmark_summary.csv/.json, training_curves.json
    └── plots/                       # 01–05 yüksek çözünürlüklü PNG grafikleri
```

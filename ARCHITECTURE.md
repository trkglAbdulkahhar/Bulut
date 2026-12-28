# IoV-MEC Safe & Carbon-Aware DRL Kaynak Zamanlama Platformu — Mimari ve MDP Tasarımı

Bu doküman, Ismail vd. (2025) *"A survey on resource scheduling approaches in multi-access edge computing environment: a deep reinforcement learning study"* derlemesi ve vize ödevinde tespit edilen araştırma açıkları temel alınarak geliştirilen hibrit **IoV-MEC (Internet of Vehicles – Multi-Access Edge Computing)** projesinin teknik mimarisini ve matematiksel MDP formülasyonunu tanımlar.

---

## 1. Proje Kapsamı ve Özgün Katkılar

Proje, 3 katmanlı **Nesne (Araçlar) – Kenar (3 Heterojen RSU + Önbellek) – Uzak Bulut** mimarisinde **3C kaynaklarını** (*Communication, Computing, Caching*) ve **kullanıcı hareketliliğini** (*handover & service migration*) tek bir ayrık karar çerçevesinde birleştirir.

Vize ödevinde literatüre getirilen iki temel eleştiri doğrudan sisteme gömülüdür:
1. **Safe-RL / SLA Koruma Katmanı (Action Masking & Shielding):** Keşif ($\epsilon$-greedy) veya aşırı yük anında son teslim süresini (deadline) ihlal edecek eylemleri yürütmeden önce maskeleyen güvenlik kalkanı.
2. **Karbon Farkında Ödül Fonksiyonu ($g\text{CO}_2$):** Her kenar düğümüne ve uzak buluta farklı karbon yoğunluğu atayarak gecikme, enerji ve karbon salımını birlikte dengeleyen çok amaçlı ödül tasarımı.

---

## 2. Sistem Topolojisi ve IoV Senaryosu

```
[Katman 1: Nesne / Araçlar]   ──(Kablosuz V2I)──▶  [Katman 2: Kenar (3 RSU + Cache)]  ──(Omurga)──▶  [Katman 3: Uzak Bulut]
  • Hareketli Araçlar (v_i)                          • RSU-1 (x=250m)  [Yeşil / Orta CPU]              • Cloud Node
  • Yerel CPU + Pil                                  • RSU-2 (x=750m)  [Hibrit / Yüksek CPU]           • Yüksek CPU, Yüksek RTT
  • Durumlu Servis Çapası (prev_rsu)                 • RSU-3 (x=1250m) [Şebeke / Düşük CPU]            • Yüksek Karbon Yoğunluğu
                                                     • RSU'lar arası servis göçü & Redis/LRU Önbellek
```

### Düğüm Parametreleri (Varsayılan Profil)

| Düğüm | Konum ($x$) | Kapsama ($R$) | İşlem Kapasitesi ($f$) | Önbellek Kapasitesi | Karbon Yoğunluğu ($I$) | Rol / Karakteristik |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Yerel Araç** | $x_t \in [0, 1500]\text{ m}$ | — | $1.5\text{ GHz}$ | — | $120\text{ gCO}_2/\text{kWh}$ | Düşük gecikme, sınırlı CPU/pil |
| **RSU-1 (`edge-1`)** | $250\text{ m}$ | $350\text{ m}$ | $8.0\text{ GHz}$ | $6$ içerik | $60\text{ gCO}_2/\text{kWh}$ | Güneş destekli **yeşil** kenar |
| **RSU-2 (`edge-2`)** | $750\text{ m}$ | $350\text{ m}$ | $14.0\text{ GHz}$ | $8$ içerik | $220\text{ gCO}_2/\text{kWh}$ | Yüksek kapasiteli **hibrit** merkez |
| **RSU-3 (`edge-3`)** | $1250\text{ m}$ | $350\text{ m}$ | $6.0\text{ GHz}$ | $4$ içerik | $380\text{ gCO}_2/\text{kWh}$ | Standart şebeke, kısıtlı kapasite |
| **Uzak Bulut (`cloud`)** | Çekirdek Ağ | Tüm yol | $40.0\text{ GHz}$ | — | $450\text{ gCO}_2/\text{kWh}$ | Yüksek işlem gücü, yüksek RTT ($\sim 45\text{ ms}$) |

> **Hareketlilik ve Kapsama Örtüşmesi:** Komşu RSU kapsama alanları $x \in [400, 600]\text{ m}$ ve $x \in [900, 1100]\text{ m}$ bölgelerinde örtüşür. Araç hızı $v \in [8, 22]\text{ m/s}$ aralığındadır. Bir aracın aktif durumlu servisi $\text{prev\_rsu} \in \{1,2,3\}$ iken farklı bir RSU $j \neq \text{prev\_rsu}$ seçildiğinde **servis göçü (stateful migration)** tetiklenir.

---

## 3. MDP Formülasyonu

Problem ayrık zamanlı bir Markov Karar Süreci $\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{P}, R, \gamma)$ olarak modellenir ($\gamma = 0.95$).

### 3.1. Durum Uzayı ($\mathcal{S} \subset [0, 1]^{22}$)

Hem Katman 1 (`sim/`) hem de Katman 2 (`cluster/scheduler`) tarafından birebir aynı sırada üretilecek **22 boyutlu** normalize durum vektörü:

| Grup | Bileşenler | Boyut | Normalizasyon / Açıklama |
| :--- | :--- | :---: | :--- |
| **Araç & Hareketlilik** | $x_t / L,\; v_t / v_{\max}$ | 2 | Konum ve hız |
| **Kablosuz Kanal Kalitesi** | $g_1, g_2, g_3$ | 3 | Aracın RSU 1–3'e göre normalize sinyal/kanal kazancı $\in [0, 1]$ |
| **Servis Çapası (`prev_rsu`)** | $\text{one-hot}(\text{prev\_rsu})$ | 3 | Aktif durumlu servisin bulunduğu RSU (yoksa `[0, 0, 0]`) |
| **Görev & İçerik** | $\tilde{D}_{\text{in}},\; \tilde{C}_{\text{cpu}},\; \tilde{\delta}_{\max},\; \hat{p}(c_{\text{id}})$ | 4 | Veri boyutu, CPU döngüsü, SLA son teslim süresi, içerik popülerliği (Zipf tahmini) |
| **Kenar Düğümleri (3 × RSU)** | $[q_j,\; h_j(c_{\text{id}}),\; \tilde{I}_j]_{j=1}^{3}$ | 9 | Her RSU için normalize kuyruk/CPU yükü $q_j$, önbellek isabet biti $h_j \in \{0,1\}$, normalize karbon yoğunluğu $\tilde{I}_j$ |
| **Bulut Durumu** | $q_C$ | 1 | Uzak bulutun normalize kuyruk/CPU yükü |
| **Toplam** | | **22** | **Tamamen $[0, 1]$ ölçekli — Train/Serve eşitliği garanti** |

### 3.2. Eylem Uzayı ($\mathcal{A} = \{0, 1, \dots, 7\}$, $|\mathcal{A}| = 8$)

Ayrık eylem uzayı; boşaltma hedefi, önbellekleme politikası ve dolaylı olarak servis göçü kararını tek adımda kodlar:

| Eylem ID | Hedef Düğüm | Önbellek Kararı | Açıklama |
| :---: | :--- | :--- | :--- |
| `0` | **Yerel Araç** | — | Görevi aracın kendi işlemcisinde çalıştır (boşaltma/göç yok) |
| `1` | **RSU-1** | Güncelleme yok | Görevi RSU-1'e boşalt (mevcut önbelleği kullan, yeni yazma yapma) |
| `2` | **RSU-2** | Güncelleme yok | Görevi RSU-2'ye boşalt (yeni yazma yapma) |
| `3` | **RSU-3** | Güncelleme yok | Görevi RSU-3'e boşalt (yeni yazma yapma) |
| `4` | **RSU-1** | **Önbellekle (LRU)** | Görevi RSU-1'e boşalt + içerik $c_{\text{id}}$'yi RSU-1 önbelleğine al |
| `5` | **RSU-2** | **Önbellekle (LRU)** | Görevi RSU-2'ye boşalt + içerik $c_{\text{id}}$'yi RSU-2 önbelleğine al |
| `6` | **RSU-3** | **Önbellekle (LRU)** | Görevi RSU-3'e boşalt + içerik $c_{\text{id}}$'yi RSU-3 önbelleğine al |
| `7` | **Uzak Bulut** | — | En yakın RSU üzerinden omurga ağ ile uzak buluta boşalt |

> **Tasarım Gerekçesi:** $|\mathcal{A}| = 8$ boyutu hafif bir Double DQN MLP ağının (`22 -> 128 -> 128 -> 8`) CPU üzerinde dakikalar içinde kararlı biçimde yakınsamasını sağlarken, popüler olmayan içeriklerle önbellek kirliliğini (*cache thrashing*) önleme becerisi de kazandırır.

---

## 4. Fiziksel Maliyet Modelleri (Gecikme, Enerji, Karbon, Göç)

Her görev $\tau_t = (D_{\text{in}}, C_{\text{cpu}}, \delta_{\max}, c_{\text{id}}, S_{\text{state}})$ için eylem $a_t$ seçildiğinde:

### 4.1. Gecikme ($T_t$, saniye)
- **Kablosuz İletim Hızı (V2I):** $R_{v,j} = B_j \log_2\left(1 + \text{SNR}_{v,j}\right)$. Araç seçilen RSU $j$'nin kapsama dışındaysa en yakın RSU üzerinden fiber omurga aktarım gecikmesi $T_{\text{bh}}$ eklenir.
- **Yerel ($a=0$):**
  $$T_{\text{loc}} = \frac{C_{\text{cpu}}}{f_{\text{loc}}}$$
- **Kenar RSU $j$ ($a \in \{1..6\}$):**
  $$T_{\text{edge},j} = T_{\text{tx}}(v \to j) + T_{\text{queue},j} + T_{\text{exec},j}(h_j) + T_{\text{mig}}(\text{prev\_rsu}, j) + T_{\text{cache}}(a)$$
  - Önbellek isabeti ($h_j = 1$) durumunda etkin hesaplama/veri yükü $\eta_{\text{hit}} \in (0, 1)$ oranında azalır (ör. $\%70$ tasarruf: $T_{\text{exec},j} = (1 - \eta_{\text{hit}})\frac{C_{\text{cpu}}}{f_j}$).
  - Durumlu servis göçü: $\text{prev\_rsu} \in \{1,2,3\}$ ve $\text{prev\_rsu} \neq j$ ise $T_{\text{mig}} = \frac{S_{\text{state}}}{R_{\text{rsu-rsu}}} + d_{\text{handoff}}$, aksi hâlde $0$.
  - Önbellek yazma ek yükü: $a \in \{4,5,6\}$ ve $h_j = 0$ ise küçük sabit yazma maliyeti $T_{\text{cache}} = d_{\text{write}}$ (örn. $3\text{ ms}$).
- **Uzak Bulut ($a=7$):**
  $$T_{\text{cloud}} = T_{\text{tx}}(v \to j_{\text{near}}) + T_{\text{core\_rtt}} + T_{\text{queue},C} + \frac{C_{\text{cpu}}}{f_C}$$

### 4.2. Enerji ($E_t$, Joule)
- **Yerel:** $E_{\text{loc}} = \kappa_{\text{loc}} f_{\text{loc}}^2 C_{\text{cpu}}$
- **Kenar RSU $j$:** $E_{\text{edge},j} = P_{\text{tx}} T_{\text{tx}} + P_{\text{edge},j} T_{\text{exec},j} + P_{\text{mig}} T_{\text{mig}}$
- **Uzak Bulut:** $E_{\text{cloud}} = P_{\text{tx}} T_{\text{tx}} + P_{\text{cloud}} T_{\text{exec},C} + P_{\text{core}} T_{\text{core\_rtt}}$

### 4.3. Karbon Salımı ($G_t$, $\text{gCO}_2$)
Enerji bileşenleri kWh'e çevrilerek ($1\text{ kWh} = 3.6 \times 10^6\text{ J}$) ilgili düğümün karbon yoğunluğu $I$ ($\text{gCO}_2/\text{kWh}$) ile çarpılır:
$$G_t = \frac{E_{\text{dev},t}}{3.6\times 10^6} I_{\text{loc}} + \frac{E_{\text{node},t}}{3.6\times 10^6} I_{\text{node}(a_t)} + \frac{E_{\text{net},t}}{3.6\times 10^6} I_{\text{grid}}$$

### 4.4. Çok Amaçlı Karbon Farkında Ödül Fonksiyonu ($R_t$)
Tüm maliyet terimleri referans üst sınırlara bölünerek $[0, 1]$ ölçeğine normalize edilir ($\tilde{T}_t = T_t / \delta_{\max}$, $\tilde{E}_t = E_t / E_{\text{ref}}$, $\tilde{G}_t = G_t / G_{\text{ref}}$, $\tilde{M}_t = T_{\text{mig}} / T_{\text{mig,ref}}$):

$$R_t = -\Big( w_L \tilde{T}_t + w_E \tilde{E}_t + w_C \tilde{G}_t + w_M \tilde{M}_t \Big) + \beta_{\text{hit}} \cdot \mathbb{I}[h_{j}=1] - \lambda_{\text{sla}} \cdot \mathbb{I}[T_t > \delta_{\max}]$$

- **Varsayılan ağırlıklar:** $w_L = 0.40,\; w_E = 0.20,\; w_C = 0.25,\; w_M = 0.15$ ($\sum w = 1.0$).
- **Önbellek isabet ödülü:** $\beta_{\text{hit}} = 0.15$.
- **SLA / Deadline ihlal cezası:** $\lambda_{\text{sla}} = 2.0$ (ek olarak orantılı aşım cezası eklenebilir).
- Ağırlıklar konfigürasyon dosyasından ve Dashboard arayüzünden değiştirilerek *"Gecikme Odaklı"* vs. *"Yeşil/Karbon Odaklı"* profiller karşılaştırılabilir.

---

## 5. Safe-RL / SLA Koruma Katmanı (Action Masking & Shielding)

Klasik DRL keşif aşamasında ($\epsilon$-greedy) veya ani trafik patlamalarında SLA ihlaline yol açan eylemler seçebilir. Bu projede **ön-kontrol kalkanı (Predictive Action Shield)** hem eğitimde hem canlı çıkarımda devreye girer:

1. **Analitik Güvenlik Tahmini:** Mevcut gözlemlenebilir durumdan ($q_j, g_j, D_{\text{in}}, C_{\text{cpu}}, \text{prev\_rsu}, h_j$) her aday eylem $a \in \mathcal{A}$ için muhafazakâr tahmini tamamlanma süresi $\hat{T}(s_t, a)$ hesaplanır.
2. **İkili Güvenlik Maskesi $m(s_t) \in \{0, 1\}^8$:**
   $$m_a(s_t) = \mathbb{I}\!\Big[\hat{T}(s_t, a) \le \rho_{\text{safe}} \cdot \delta_{\max} \;\land\; q_{\text{target}(a)} < q_{\text{crit}}\Big]$$
   - Güvenlik payı: $\rho_{\text{safe}} = 0.95$ (stokastik ağ dalgalanmalarına karşı $\%5$ tampon).
   - Aşırı yük eşiği: $q_{\text{crit}} = 0.92$.
3. **Eylem Seçim Kuralı:**
   - **Normal Durum ($\sum_a m_a(s_t) > 0$):**
     - Geçersiz eylemlerin Q değerleri $-\infty$ ile maskelenir: $\tilde{Q}(s_t, a) = Q(s_t, a)$ eğer $m_a = 1$, aksi hâlde $-\infty$.
     - Keşif adımında rastgele seçim **yalnızca** $\{a : m_a = 1\}$ kümesinden yapılır; sömürüde $a_t = \arg\max_a \tilde{Q}(s_t, a)$ seçilir.
   - **Acil Durum Yedek Planı ($\sum_a m_a(s_t) = 0$, tüm düğümler yoğun):**
     - Kalkan devreye girer ve SLA aşımını en aza indiren en düşük gecikmeli eylemi zorunlu kılar:
       $$a_t = \arg\min_{a \in \mathcal{A}} \hat{T}(s_t, a)$$
4. **Ablasyon ve İzlenebilirlik:** Kalkan tek bir bayrakla (`use_safe_shield=True/False`) açılıp kapatılabilir. Böylece **Double DQN (Maskesiz)** ile **Safe Double DQN (Maskeli)** doğrudan kıyaslanır ve kalkan müdahale oranı (`shield_intervention_rate`) raporlanır.

---

## 6. Algoritmalar ve Kıyaslama Metrikleri

### 6.1. Karşılaştırılacak Yöntemler
| Yöntem | Tip | Karar Mantığı |
| :--- | :--- | :--- |
| **Local-Only** | Baseline | Her zaman $a = 0$ (araç üzerinde çalıştır) |
| **Nearest Edge** | Baseline | En yüksek kanal kazançlı (en yakın) RSU'ya boşalt + önbellekle |
| **Round-Robin** | Baseline | Görevleri sırayla RSU-1, RSU-2, RSU-3'e dağıt (yük/konum farkındalığı yok) |
| **Greedy (Latency-Aware)** | Baseline | Anlık en düşük tahmini gecikmeyi veren düğümü seç (karbon/uzun vadeli önbellek farkındalığı yok) |
| **Double DQN (Standart)** | DRL | Çift ağlı (online + target) hafif MLP (`22 -> 128 -> 128 -> 8`), Safe-RL kapalı |
| **Safe Carbon-Aware Double DQN** | DRL (Önerilen) | Double DQN + Safe-RL Action Masking + Karbon farkında ödül |

### 6.2. Dışa Aktarılacak Metrikler (`results/metrics/`)
- **Gecikme:** Ortalama gecikme (ms), `p95` ve `p99` gecikme (ms)
- **SLA / QoS:** SLA ihlal oranı (`%`), Safe-RL müdahale oranı (`%`)
- **Enerji ve Sürdürülebilirlik:** Görev başı ortalama enerji (J), toplam ve görev başı karbon salımı ($\text{gCO}_2$)
- **3C & Hareketlilik:** Önbellek isabet oranı (`Cache Hit Rate %`), servis göç sayısı ve ortalama göç maliyeti (ms), RSU yük dağılımı standart sapması (yük dengesi)

---

## 7. Hibrit Sistem Mimarisi (Katman 1 $\rightarrow$ Katman 2 Köprüsü)

### Katman 1: Simülasyon ve Eğitim (`sim/`)
- **Teknoloji:** Python, `gymnasium`, `torch` (CPU), `numpy`, `pandas`, `matplotlib`.
- **Tekrarlanabilirlik:** Sabit rastgele tohum (`seed=42`) ile eğitim ve test ayrımı.
- **Çıktılar:**
  - `results/models/safe_ddqn.pt` + `model_config.json` (normalizasyon sabitleri ve ağ hiperparametreleri)
  - `results/metrics/benchmark_summary.csv` & `benchmark_summary.json`
  - `results/plots/*.png` (eğitim yakınsama eğrisi, gecikme/p99, $g\text{CO}_2$, SLA ihlali, cache hit kıyaslamaları)

### Katman 2: Gerçek Konteyner Test Yatağı (`cluster/` & `dashboard/`)
- **Docker Compose Servisleri (7 servis):**
  1. `edge-1` (FastAPI — Yeşil RSU-1, $8\text{ GHz}$ profili, $60\text{ gCO}_2/\text{kWh}$)
  2. `edge-2` (FastAPI — Hibrit RSU-2, $14\text{ GHz}$ profili, $220\text{ gCO}_2/\text{kWh}$)
  3. `edge-3` (FastAPI — Standart RSU-3, $6\text{ GHz}$ profili, $380\text{ gCO}_2/\text{kWh}$)
  4. `cloud` (FastAPI — Uzak Bulut, $40\text{ GHz}$ profili, $45\text{ ms}$ temel RTT, $450\text{ gCO}_2/\text{kWh}$)
  5. `redis` (Redis 7 — RSU başına anahtar öneki ve LRU politikasıyla gerçek kenar önbelleği)
  6. `scheduler` (FastAPI — `safe_ddqn.pt` modelini yükler, canlı telemetriden 22 boyutlu $s_t$ vektörünü üretir, Safe-RL maskesini uygular, seçilen konteynere gerçek HTTP isteği atar ve karar/metrik akışını WebSocket/REST ile yayınlar)
  7. `workload-gen` (Python — Hareketli IoV araç yörüngeleri ve gerçek zamanlı HTTP görev istekleri üretir)
- **Ağ Gecikmesi Stratejisi:** İşletim sistemi/yetki (`NET_ADMIN` / `tc`) bağımlılığı yaratmamak için kablosuz V2I iletim, RSU-arası göç ve bulut RTT gecikmeleri doğrudan FastAPI servis/middleware katmanında `asyncio.sleep` ile deterministik + jitter'lı olarak uygulanır.
- **Web Dashboard (`dashboard/`):**
  - **Sekme 1 — Canlı IoV & Konteyner İzleme:** 1500m yol koridoru üzerinde hareket eden araçlar, 3 RSU kapsama halkası, anlık boşaltma/göç/önbellek okları, canlı politika değiştirici (`Nearest Edge` / `Greedy` / `Safe Double DQN`), anlık gecikme, $g\text{CO}_2$, SLA ve RSU yük göstergeleri.
  - **Sekme 2 — Simülasyon Kıyaslama Raporu:** Katman 1'den üretilen `.json` sonuçları ve grafiklerle 6 algoritmanın yan yana değerlendirmesi.

---

## 8. Klasör Yapısı

```text
bulut/
├── ARCHITECTURE.md                  # Teknik mimari ve MDP formülasyonu (Faz 1)
├── sim/                             # Katman 1: Simülasyon, Baseline'lar ve Double DQN
│   ├── envs/                        # Gymnasium IoV-MEC ortamı & fiziksel maliyet modelleri
│   ├── agents/                      # Double DQN, Safe-RL Shield, Baseline zamanlayıcılar
│   └── experiments/                 # Eğitim, kıyaslama, ablasyon ve grafik üretimi
├── cluster/                         # Katman 2: Docker Compose gerçek konteyner test yatağı
│   ├── edge_node/                   # FastAPI Edge/RSU servisi (3 farklı profille ayağa kalkar)
│   ├── cloud_node/                  # FastAPI Uzak Bulut servisi
│   ├── scheduler/                   # FastAPI DRL Scheduler (.pt + Safe-RL + Redis)
│   └── workload_gen/                # Canlı IoV araç hareketlilik & istek üreticisi
├── dashboard/                       # Canlı harita + telemetri + kıyaslama Web arayüzü
└── results/                         # Çıktılar (tekrarlanabilir deney artefaktları)
    ├── models/                      # Eğitilmiş .pt ağırlıkları ve konfigürasyon
    ├── metrics/                     # .csv ve .json deney metrikleri
    └── plots/                       # Rapor ve sunum grafikleri (.png)
```

---

## 9. Uygulama Fazları

- **Faz 1 (Tamamlandı):** Klasör yapısı ve MDP/Mimari dokümantasyonu (`ARCHITECTURE.md`).
- **Faz 2 (Sıradaki):** Katman 1 — IoV-MEC Gymnasium ortamı, fiziksel maliyet/karbon/hareketlilik motoru, Safe-RL kalkanı ve 4 Baseline algoritmanın doğrulanması.
- **Faz 3:** Double DQN eğitimi (standart + Safe Carbon-Aware), ablasyon deneyleri, `.pt` / `.csv` / `.json` ve grafik üretimi.
- **Faz 4:** Katman 2 — Docker Compose konteyner kümesi (3 Edge + Cloud + Redis + DRL Scheduler + Workload Generator) ve Web Dashboard.
- **Faz 5:** Uçtan uca doğrulama, demo senaryosu ve final raporu/sunum için özet bulgular.

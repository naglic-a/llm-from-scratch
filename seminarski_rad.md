# Teorijske Osnove i Arhitektura Velikih Jezičkih Modela: Duboka Analiza Mehanizama

**Autor:** Ime Prezime

## Apstrakt
Ovaj rad pruža dubinsku analizu teorijskih osnova i matematičkih mehanizama koji stoje iza modernih Velikih Jezičkih Modela (LLM). Fokus rada je na dekonstrukciji arhitekture Generativnih Pre-treniranih Transformera (GPT). Rad detaljno analizira linearnu algebru samo-pažnje (*Self-Attention*), algoritamske aspekte tokenizacije *Byte-Pair Encoding* (BPE) i optimizaciju funkcija gubitka tokom pre-treninga. Istražuju se i mehanizmi inferencije poput *KV Caching*-a, matematička svojstva rotacionih pozicionih embedinga (RoPE), kao i prelazak na sisteme sa rekurzivnim samousavršavanjem, gde modeli preuzimaju arhitekturni inženjering od ljudi.

## 1. Uvod
Procesiranje prirodnog jezika pretrpelo je korenitu promenu pojavom arhitekture Transformera [1]. Za razliku od rekurentnih neuronskih mreža (RNN) koje pate od problema iščezavajućih gradijenata (Vanishing Gradient Problem) usled propagacije kroz vreme (BPTT), Transformer rešava problem dugoročnih zavisnosti u tekstu putem direktnih asocijativnih veza unutar mehanizma pažnje. Veliki jezički modeli iz GPT serije [2] iskorišćavaju paralelizaciju koju ova arhitektura nudi kako bi učili distribuciju verovatnoće jezika nad ogromnim količinama podataka. Cilj ovog rada je da detaljno i matematički dekonstruiše mehanizme koji deluju "ispod haube" ovakvih modela.

## 2. Arhitektura Transformera i GPT Model
Standardni GPT model baziran je na "dekoder-samo" (decoder-only) varijanti Transformera. Srž ovog bloka čine slojevi višestruke pažnje (*Multi-Head Attention*) praćeni slojevima normalizacije i unaprednim neuronskim mrežama (*Feed-Forward Networks*).

### 2.1 Matematika Mehanizma Pažnje
U jezgru modela nalazi se mehanizam skalirane pažnje. Za datu ulaznu matricu $X \in \mathbb{R}^{N \times d}$ (gde je $N$ dužina sekvence, a $d$ dimenzija modela), model prvo vrši tri linearne projekcije koristeći težinske matrice $W^Q, W^K, W^V \in \mathbb{R}^{d \times d_k}$:

$$ Q = X W^Q, \quad K = X W^K, \quad V = X W^V $$

Vektori Upita ($Q$) i Ključeva ($K$) služe za računanje sličnosti između svih tokena u sekvenci. Pažnja se dobija skaliranim skalarnim proizvodom:

$$ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right)V $$

**Zašto deljenje sa $\sqrt{d_k}$?** 
Ukoliko su komponente vektora $Q$ i $K$ nezavisne slučajne promenljive sa srednjom vrednošću $0$ i varijansom $1$, njihov skalarni proizvod $q \cdot k$ će imati varijansu $d_k$. Za velike vrednosti $d_k$, skalarni proizvod postaje ekstremno veliki po apsolutnoj vrednosti. Ovo gura *softmax* funkciju u regione gde su gradijenti beskonačno mali (saturacija), sprečavajući mrežu da uči (*vanishing gradients*). Deljenje sa $\sqrt{d_k}$ normalizuje varijansu nazad na $1$.

**Višestruka pažnja (Multi-Head Attention):**
Umesto jedne matrice pažnje, operacija se deli na $h$ paralelnih "glava". Svaka glava uči različit podprostor reprezentacije (npr. jedna glava prati sintaksu, druga glava prati zamenice). Izlazi glava se konkateniraju i projektuju završnom matricom $W^O$.

### 2.2 Kauzalno Maskiranje
Autoregresivni modeli uče predviđanje sledeće reči, što znači da $i$-ti token sme da zavisi samo od tokena od pozicije $1$ do $i$. U mehanizmu pažnje, pre primene *softmax* funkcije, matrica $Q K^T$ se maskira matricom $M$ (čiji su elementi iznad glavne dijagonale $-\infty$, a ostali $0$). Kada se primeni eksponencijalna funkcija unutar *softmax*-a, $e^{-\infty}$ postaje $0$, čime pažnja ka budućim tokenima postaje nulta, sprečavajući "gledanje u budućnost" (Data Leakage) tokom treninga.

### 2.3 Poziciono Kodiranje (Absolute vs RoPE)
Kako je operacija množenja matrica unutar pažnje invarijantna na permutacije, modelu se mora eksplicitno ubrizgati informacija o poziciji. Klasičan pristup (koji koristi naš model) jeste apsolutno poziciono kodiranje (sabiranje ulaznog vektora reči sa uvežbanim vektorom pozicije).

U modernim sistemima, standard je **RoPE (Rotary Position Embedding)** [3]. RoPE ne sabira vektore; umesto toga, vektori $Q$ i $K$ se rotiraju u višedimenzionalnom prostoru za ugao koji zavisi od njihove apsolutne pozicije $m$. Zbog svojstava trigonometrijskih funkcija i rotacionih matrica $R$, pokazano je da skalarni proizvod dva rotirana vektora zavisi isključivo od njihove relativne udaljenosti $(m - n)$:

$$ \langle R_m q, R_n k \rangle = q^T R_{m-n} k $$

Ovo modelu daje snažnu induktivnu pristrasnost (Inductive Bias) da su susedne reči relevantnije i omogućava generalizaciju na sekvence mnogo duže od onih viđenih u treningu.

### 2.4 Pre-LayerNorm i Protok Signala
Matematička definicija normalizacije sloja glasi:
$$ \text{LayerNorm}(x) = \gamma \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta $$
gde su $\gamma$ i $\beta$ parametri koji se uče. GPT modeli koriste *Pre-LayerNorm* arhitekturu: normalizacija se vrši *pre* samog bloka pažnje i feed-forward bloka, dok je rezidualna (preskočna) veza čista operacija sabiranja ($x_{l+1} = x_l + F(\text{Norm}(x_l))$). Ovo osigurava da gradijenti iz loss funkcije mogu teći direktno ka početnim slojevima bez ikakve atenuacije, dramatično ubrzavajući konvergenciju dubokih mreža.

## 3. Teorija Tokenizacije (Byte-Pair Encoding)
Jezički modeli ne procesiraju sirov tekst usled nepostojanja univerzalnih granica reči u nekim jezicima (npr. Kineski) i problema ogromnih rečnika koji uzrokuju OOV (*Out-of-Vocabulary*) greške. BPE (Byte-Pair Encoding) algoritam rešava ovo uspostavljanjem hijerarhije pod-reči.

Algoritam započinje posmatranjem celokupnog korpusa kao skupa pojedinačnih bajtova (veličina rečnika 256). U svakoj iteraciji:
1. Računa se frekvencija svih parova susednih tokena u tekstu.
2. Nalazi se par $(a, b)$ sa najvećom frekvencijom.
3. Kreira se novo pravilo spajanja (merge rule): $ab \rightarrow c$.
4. Rečnik se proširuje novim tokenom $c$, a tekst se ažurira.

Ovaj pohlepni (*greedy*) algoritam se ponavlja dok se ne dostigne ciljna veličina rečnika (npr. 8192). BPE osigurava da izuzetno česte reči dobiju pojedinačni token (štedeći memoriju modela), dok se retke reči rastavljaju na prefikse, sufikse ili na same karaktere, osiguravajući da model može tokenizovati bilo koji uneti tekst, bez izuzetka.

## 4. Matematika Pre-treninga i Inferencije
### 4.1 Cross-Entropy Loss
LLM je u osnovi složen klasifikacioni model koji na izlazu projektuje skrivena stanja u vektor dužine rečnika (logits $Z \in \mathbb{R}^{|V|}$). Ovaj vektor prolazi kroz *softmax* funkciju generišući raspodelu verovatnoće $P$. Obuka se sprovodi nadgledanim učenjem nad "pomerenom" (shifted) sekvencom – ulaz je $X_{[0:t-1]}$, a cilj $X_{[1:t]}$. Optimizuje se funkcija unakrsne entropije (Cross-Entropy Loss):

$$ \mathcal{L}_{CE} = - \sum_{t=1}^{T} \log P(x_t | x_1, \dots, x_{t-1} ; \Theta) $$

Cilj optimizatora (AdamW) je promena težina $\Theta$ tako da se minimizuje ovo odstupanje.

### 4.2 Optimizacija Inferencije: KV Caching
Tokom treninga, LLM procesira sve tokene paralelno. Međutim, tokom generisanja (inferencije), proces je strogo autoregresivan. Za računanje $t$-tog tokena, mehanizmu pažnje su potrebni Upit $q_t$, ali i svi prethodni Ključevi ($K_{1:t}$) i Vrednosti ($V_{1:t}$). 

Ukoliko bi se u svakom koraku sve računalo iz početka, složenost bi iznosila $\mathcal{O}(N^2)$. Tehnika **KV Caching** rešava ovaj problem "pamćenjem" matrica $K$ i $V$ iz prošlih iteracija unutar VRAM-a. U iteraciji $t$, mreža prolazi isključivo vektor poslednjeg tokena $x_t$, računa samo $q_t$, $k_t$ i $v_t$, i vrši konkatenaciju novih parova na postojeći keš:
$$ K_{1:t} = [K_{1:t-1}; k_t] \quad \text{i} \quad V_{1:t} = [V_{1:t-1}; v_t] $$
Ovim se kompleksnost generisanja pojedinačnog tokena matematički svodi na linearnu promenu $\mathcal{O}(N)$.

## 5. Post-Trening i Kognitivne Sposobnosti: Kako LLM rešava kompleksne probleme
Ono što model nauči tokom pre-treninga (faza predviđanja sledeće reči) čini ga izuzetno elokventnim, ali ne nužno "inteligentnim" u smislu rešavanja složenih višestepenih problema. Ono što modele danas izdvaja od jednostavnih generatora teksta jeste serija masivnih post-trening intervencija koje se uopšte ne nalaze u bazičnim implementacijama.

### 5.1 Alignment (Usklađivanje): Od PPO do DPO
Pre-trenirani model je grub odraz sirovog interneta. Da bi model postao koristan, bezbedan i pratio format pitanja, on mora biti usklađen (*aligned*) sa ljudskim preferencijama.
Tradicionalni **RLHF (Reinforcement Learning from Human Feedback)** [4] podrazumeva trening eksternog *Reward Modela* (RM). Ljudi ocenjuju hiljade izlaza, a RM uči da predvidi skalarnu vrednost nagrade $r(x,y)$. Glavni model se tada prilagođava maksimizujući ovu nagradu pomoću **PPO (Proximal Policy Optimization)** algoritma, uz ograničenje KL divergencije kako se model ne bi previše udaljio od svoje originalne distribucije (sprečavanje fenomena "zaboravljanja").

S obzirom na to da je PPO izuzetno matematički i resursno nestabilan, danas dominira **DPO (Direct Preference Optimization)**. DPO teorijski dokazuje da se optimalna polisa (policy) može izvesti direktno bez treniranja RM-a. Optimizaciona funkcija DPO-a izgleda ovako:
$$ \mathcal{L}_{DPO} = - \log \sigma \left( \beta \log \frac{\pi_\theta(y_w | x)}{\pi_{ref}(y_w | x)} - \beta \log \frac{\pi_\theta(y_l | x)}{\pi_{ref}(y_l | x)} \right) $$
Ovde je $y_w$ (pobednički/preferirani odgovor), $y_l$ (odbačeni odgovor), $\pi_\theta$ aktivni model koji treniramo, a $\pi_{ref}$ zamrznuta referentna mreža. Model se penalizuje ukoliko preferiranom odgovoru dodeli manju verovatnoću nego nepoželjnom, svodeći tešku *Reinforcement Learning* optimizaciju na stabilan problem klasifikacije (Cross-Entropy).

### 5.2 Paradigma Rezonovanja: Sistem 1 naspram Sistema 2 (Chain-of-Thought)
Najveći izazov kod autoregresivnih modela jeste "konstantno vreme razmišljanja" po tokenu. Za trivijalno pitanje "Koji je glavni grad Francuske?", model troši identičan broj množenja matrica po generisanom slovu, kao i za logički problem "Koji su koreni ovog kompleksnog polinoma?". Ovo je kognicija poznata kao **Sistem 1** (brzo, intuitivno odgovaranje).

Da bi LLM rešavao kompleksne matematičke ili logičke zadatke, mora se prebaciti u **Sistem 2** (sporo, analitičko rezonovanje). Koncept **Chain-of-Thought (CoT)**, koji su formalno prvi uveli Jason Wei i istraživači iz *Google Brain* tima 2022. godine [5], omogućava upravo to. Forsiranjem modela da generiše stotine ili hiljade međukoraka pre nego što ispiše finalni odgovor, modelu se matematički dozvoljava eksponencijalno više iteracija propuštanja kroz Transformer slojeve. Ovi skriveni tokeni služe kao eksterni "scratchpad" na koji model smešta međurezultate izbegavajući limitiranost sopstvene interne aktivacione memorije.

### 5.3 Otkriće Logike kroz Reinforcement Learning (OpenAI o1 i DeepSeek-R1)
Iako je CoT postavio temelje, prava revolucija nastala je prelaskom sa prostog *promptovanja* (navođenja modela da razmišlja) na modelovanje sistema koji su suštinski istrenirani da rezonuju od samog početka. Ovaj proboj napravio je model **OpenAI o1** (septembar 2024.), koji je po prvi put dokazao da veliko ulaganje procesorske moći (Compute) u vreme inferencije drastično podiže inteligenciju. 

Nedugo zatim, model **DeepSeek-R1** [6] (i njegova čista RL verzija *DeepSeek-R1-Zero*) potpuno je demistifikovao i otvorio ovaj proces javnosti. Umesto da se oslanja na Supervised Fine-Tuning (SFT) gde bi ljudi pisali hiljade šablona za "tačno razmišljanje", DeepSeek je iskoristio isključivo učenje potkrepljivanjem (Reinforcement Learning) nad čistim baznim modelom, koristeći inovativni algoritam **GRPO (Group Relative Policy Optimization)**. 

Modelu se daju matematički ili programerski zadaci sa **jasno proverljivim krajnjim rezultatom** (Verifiable Reward). Ukoliko model stigne do tačnog rezultata (npr. prođe unit testove), celokupan njegov "tok misli" dobija pozitivnu nagradu. Kroz milione ovakvih iteracija, model spontano i matematički "otkriva" superiorne kognitivne strategije koje mu ljudi nikada nisu eksplicitno isprogramirali. 

Ova arhitektura omogućava nastanak naprednih fenomena razmišljanja takozvanim "Aha!" momentom tokom treninga:
- **Samo-ispravljanje (Self-Correction / Backtracking):** Mreža sama uči da ispiše sekvence poput "Čekaj, ova pretpostavka je pogrešna, vratiću se i probati drugi pristup", anulirajući efekte svojih prethodnih matematičkih grešaka.
- **Dekompoziciju (Decomposition):** Deljenje velikog problema u male funkcije pre donošenja zaključka.

### 5.4 Test-Time Compute (Skaliranje Inferencije)
Kao rezultat RL-a zasnovanog na nagradama za rezonovanje, težište računarskih resursa prelazi sa treninga na samu upotrebu modela. Što model generiše više skrivenih tokena za rezonovanje u fazi inferencije, matematička verovatnoća dolaska u željeno stanje (pronalaženje tačnog rešenja) logaritamski raste. Ovo redefiniše zakone skaliranja (*Scaling Laws*) pokazujući da ulaganje ogromne količine procesorske moći u vreme *testiranja/inferencije* može nadmašiti gigante koji su samo masivno pre-trenirani [7]. Rad Snella et al. pokazuje da se primenom "compute-optimal" strategije koja adaptivno menja alokaciju test-time resursa zavisno od težine samog upita (prompta), može postići i do 4 puta veća efikasnost nego čistim "best-of-N" generisanjem.

### 5.5 Mixture of Experts (MoE)
Kako povećanje parametara direktno proporcionalno spušta pre-training loss, cilj je napraviti što veći model bez eksponencijalnog povećanja cene inferencije. Kod arhitekture razređenih eksperata (MoE) [8], *Feed-Forward* mreža se deli na npr. 8 paralelnih ekspertskih mreža ($E_1, \dots, E_8$). Ispred njih stoji *Router* sloj (gating mreža):

$$ \text{MoE}(x) = \sum_{i=1}^{n} G(x)_i E_i(x) $$

Router funkcija $G(x)$ dodeljuje nultu verovatnoću većini eksperata, birajući samo (npr.) 2 (Top-K routing) za obradu konkretnog tokena. Ovo omogućava da model ima 100 milijardi parametara, dok tokom prolaza (forward pass) koristi svega 25 milijardi (aktivni parametri).


## 6. Perspektive: Istinsko Rekurzivno Samousavršavanje
Krajnji teorijski domet arhitekture jezičkih modela je sposobnost sistema da samostalno menja i unapređuje strukturu svoje sopstvene neuralne mreže. Rad *"The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement"* [9] (objavljen od strane grupe istraživača sa univerziteta Tsinghua, Shanghai Jiao Tong i ByteDance-a) predstavlja fundamentalnu taksonomiju za evaluaciju ovakvih sistema. Rad tvrdi da većina današnjih "samo-unapređujućih" sistema zapravo samo automatizuje egzekuciju pravila koja su dizajnirali ljudi.

Autori uvode okvir poznat kao **Skala Autonomije (Autonomy Ladder)** u pet koraka, klasifikujući AI sisteme od onih koji samo vrše *egzekuciju* poboljšanja (nivo 1), preko modela koji biraju sopstvenu *strategiju* (nivo 2) i adaptiraju se na *okruženje* (nivo 4), do finalnog nivoa 5 — **Rekurzivno Meta-Poboljšanje (Recursive Meta-Improvement)**. Na ovom, poslednjem nivou, veštačka inteligencija preuzima kontrolu nad samim algoritmima kojima se ocenjuje i stvara sledeća verzija nje same, ostvarujući takozvani zatvoreni proces (*closed-loop*) i čineći je ujedno "poslednjom veštačkom inteligencijom koju su izgradili ljudi". 

Da bi se ovaj napredak kvantifikovao, u radu se uvodi *Headroom-Closed Index* (HCI) metrika. Studija pokazuje da iako LLM-ovi pokazuju genijalne rezultate u domenskom rezonovanju, njihov kapacitet u programiranju alatki (*tool agent utilization*) i meta-poboljšanjima softverskog inženjeringa još uvek kaska. Ipak, uz fuziju *Chain-of-Thought* arhitekture, Reinforcement Learning-a i sposobnosti generisanja čistog koda, eksponencijalni rast inteligencije izvan ljudske kontrole postaje teorijski rigorozno moguć.

## 7. Zaključak
Razlaganje modernog Velikog Jezičkog Modela na fundamentalne operacije linearne algebre, verovatnoće i algoritamske strukture objašnjava "inteligenciju" modela ne kao magiju, već kao izuzetan inženjerski poduhvat maksimizacije paralelizacije. Duboko u neuralnoj mreži, mehanizmi skalirane samo-pažnje, pametne tokenizacije i kauzalnog maskiranja stvorili su savršen supstrat koji kroz algoritme optimizacije loss funkcija kompresuje ogromnu količinu znanja. Pravci razvoja kao što su RoPE pozicioniranje, usklađivanje polise preko DPO-a, Test-Time Compute, i teorijski okviri rekurzivnog unapređenja arhitekture nagoveštavaju da potencijali Transformera tek počinju da se otkrivaju u potpunosti.

---

## 8. Literatura
1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). *Attention is all you need*. Advances in neural information processing systems, 30.
2. Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI blog, 1(8), 9.
3. Su, J., Lu, Y., Pan, S., Murtadha, A., Bo, W., & Liu, Y. (2024). *Roformer: Enhanced transformer with rotary position embedding*. Neurocomputing, 568.
4. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., ... & Lowe, R. (2022). *Training language models to follow instructions with human feedback*. Advances in Neural Information Processing Systems, 35.
5. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Xia, F., Chi, E., ... & Zhou, D. (2022). *Chain-of-thought prompting elicits reasoning in large language models*. Advances in neural information processing systems, 35.
6. Guo, D., et al. (DeepSeek AI). (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. arXiv preprint.
7. Snell, C., Lee, J., Xu, K., & Kumar, A. (2024). *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*. arXiv preprint.
8. Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). *Outrageously large neural networks: The sparsely-gated mixture-of-experts layer*. arXiv preprint arXiv:1701.06538.
9. Li, Z., et al. (2026). *The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement*. arXiv preprint arXiv:2609.11873.

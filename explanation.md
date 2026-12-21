# Razlaga naloge - priprava na zagovor

Dokument sledi poglavjem v `naloga05.ipynb`. Pri vsakem poglavju je razloženo, kaj se dogaja v kodi, kaj pomenijo rezultati in kaj lahko vprašajo na zagovoru.

**Na kratko o celotni nalogi:** imamo proces razvoja programske opreme (9 korakov × 21 iteracij = 189 vrstic). Iščemo, kaj vpliva na dve vrsti izgub (muda): **čakanje** in **napake**. Zgradili smo 6 modelov treh tipov:

| Tip | Ciljna spremenljivka (Y) | Modeli |
|---|---|---|
| Linearna regresija | `log_waiting` - koliko čakanja (zvezno) | M1, M2, M3 |
| Logistična regresija | `has_errors_bin` - ali ima korak napako (0/1) | M4, M5 |
| Ordinalna regresija | `waiting_level` - stopnja čakanja (Brez < Zmerno < Visoko) | M6 |

Najboljši model je **M2** (linearni): `log_waiting ~ log_duration + errors + C(activity_type)`.

Struktura kode:
- `podatki.py` - nalaganje Excela, preverjanje podatkov, izračun izpeljanih spremenljivk,
- `modeli.py` - funkcije za prileganje modelov, tabele koeficientov, teste predpostavk, križno validacijo in grafe,
- `naloga05.ipynb` - kliče te funkcije in prikaže rezultate s komentarji.

Uporabljene knjižnice: `pandas` (tabele), `statsmodels` (regresijski modeli in testi), `scikit-learn` (razdelitev za CV, AUC), `scipy` (statistični testi), `matplotlib` (grafi).

---

## 1 Priprava podatkov

`podatki.get_data()` prebere `baza.xlsx` (list "List1") in naredi dve stvari:

1. **`load_data`** vzame samo 8 stolpcev, ki jih rabimo (iteracija, št. koraka, korak, vloga, trajanje, čakanje, tip aktivnosti, napake), jih preimenuje v angleška imena, pretvori v številke in preveri, da ni neznanih vrednosti (npr. tipkarska napaka pri vlogi). Desno v Excelu so pomožne tabele iz vaje 4, te ignoriramo.
2. **`add_derived_variables`** doda nove spremenljivke:
   - `total = duration + waiting` (pretočni čas koraka),
   - `log_duration`, `log_waiting` = log(x + 1),
   - `has_errors_bin` = 1, če je napak > 0,
   - `waiting_share` = waiting / total in iz tega `waiting_level` (Brez / Zmerno / Visoko),
   - `phase` = koraki 1-3 zgodnja faza, 4-6 izvajanje, 7-9 zaključna faza,
   - `role_group` = Poslovne (vodja, stranka) ali Izvedbene (vsi ostali),
   - `z_*` = standardizirane vrednosti (povprečje 0, SD 1).

**Zakaj log(x + 1) in ne log(x)?** Ker ima 55 % korakov čakanje 0, log(0) pa ne obstaja. Z +1 dobimo log(1) = 0, torej korak brez čakanja ostane 0.

### 1.1 Kontrola kakovosti podatkov

Tabela preveri: 189 vrstic, 21 iteracij, vsaka ima natanko 9 korakov, ni manjkajočih vrednosti, ni podvojenih vrstic, ni negativnih časov ali napak. Podatki so torej čisti in jih ni bilo treba popravljati.

**Možno vprašanje:** *Zakaj je to pomembno?* - Regresija tiho izpusti vrstice z manjkajočimi vrednostmi ali pa jih napačno obravnava; negativen čas bi pomenil napako pri vnosu.

### 1.2 Opis spremenljivk

Tabela `VARIABLES` za vsako spremenljivko pove tip (zvezna, števna, kategorična, binarna, ordinalna), enoto, pomen v procesu in vlogo v modelih (X = prediktor, Y = ciljna spremenljivka).

Pojmi, ki jih moraš znati razložiti:
- **VA** (value added) - korak, ki doda vrednost za stranko (npr. razvoj, UX prototip),
- **NNVA** (necessary non-value added) - ne doda vrednosti, a je potreben (zbiranje zahtev, nalaganje na testno okolje),
- **NVA** (non-value added) - čista izguba, ki bi jo idealno odstranili (pregled kode, QA, odprava napak, končno testiranje - v naši bazi tako označeni),
- **čakanje** je ena od 7 vrst muda (izgub) v Lean.

`errors` je pri linearnih modelih X (prediktor), pri logističnem modelu pa iz njega naredimo Y (`has_errors_bin`), zato "X / Y".

### 1.3 Opisna statistika

`describe()` pokaže povprečje, SD, min, kvartile in max:
- trajanje: povprečje 9,5 h, mediana 4 h, max 160 h,
- čakanje: povprečje 4,3 h, mediana **0**, max 96 h,
- napake: povprečje 1,3, od 0 do 5.

Histogrami pokažejo porazdelitev pred in po logaritmiranju, v naslovu je koeficient asimetrije (skewness).

**Desna asimetrija:** asimetrijo poimenujemo po **repu**, ne po vrhu. Večina vrednosti je majhnih (visok stolpec levo), nekaj pa je zelo velikih (dolg rep v desno) - to je desna (pozitivna) asimetrija. Potrditev: povprečje (4,3) je veliko večje od mediane (0), ker ga velike vrednosti vlečejo navzgor.

Po logaritmiranju asimetrija pri čakanju pade s približno 4,8 na 1,5. Ni pa popolnoma odpravljena, ker 55 % ničel ostane na enem mestu (stolpec pri 0).

**Zakaj logaritmiramo?**
- linearna regresija predpostavlja normalne napake napovedi in konstantno varianco - dolg rep to pokvari,
- ekstremne vrednosti (96 h čakanja) bi sicer preveč vplivale na koeficiente,
- učinki postanejo relativni (v %), kar je pri časih bolj smiselno: 1 h več pri koraku z 2 h ni isto kot 1 h več pri koraku s 100 h.

### 1.4 Ciljne spremenljivke za logistično in ordinalno regresijo

- `has_errors_bin`: 64 korakov brez napak, 125 z napako. Razreda nista popolnoma uravnotežena, a dovolj, da logistična regresija deluje.
- `waiting_level`: Brez 104, Zmerno 45, Visoko 40. Meje: 0 % čakanja = Brez, do 25 % deleža čakanja v času koraka = Zmerno, nad 25 % = Visoko.

**Zakaj delež in ne ure?** Delež pove, kolikšen del časa koraka je izguba, ne glede na to, ali je korak dolg ali kratek. 25 % je naša odločitev (smiselna meja, da sta zgornji kategoriji približno enako veliki).

**Zakaj preverjamo uravnoteženost?** Če bi bila ena kategorija zelo majhna (npr. 5 primerov), model ne bi imel dovolj podatkov, da se je nauči, in bi jo kar ignoriral. Za primerjavo je pomembno tudi, da najpogostejša kategorija predstavlja 104/189 = 55 % - to je točnost, ki bi jo dobili brez modela (vedno ugibaj "Brez").

### 1.5 Korelacije med številskimi spremenljivkami

Spearmanova korelacija med `log_waiting`, `log_duration`, `errors` in `step_no`.

**Zakaj Spearman in ne Pearson?**
- Pearson meri linearno povezavo in predpostavlja približno normalne podatke,
- Spearman podatke najprej spremeni v range (1., 2., 3. ...) in meri **monotono** povezavo (ko ena raste, raste tudi druga, ne nujno premočrtno),
- naši podatki niso normalni (veliko ničel, napake so števne vrednosti 0-5, `step_no` je samo vrstni red), zato je Spearman primernejši in manj občutljiv na osamelce.

**Rezultati:** vse korelacije so šibke (0,19-0,25). To pomeni:
- vsak prediktor sam po sebi le malo pove o čakanju (zato bodo R² nizki),
- prediktorji med sabo niso močno povezani, zato **ni multikolinearnosti** (problem bi bil pri |r| > 0,7-0,8).

---

## 2 Gradnja modelov

**Formule (Wilkinsonova notacija)**, ki jih uporablja `statsmodels`:
- `y ~ x1 + x2` - y je odvisen od x1 in x2,
- `C(x)` - x obravnavaj kot kategorično spremenljivko; ustvari se ena **dummy** spremenljivka (0/1) za vsako kategorijo razen referenčne,
- `a * b` - pomeni `a + b + a:b`, kjer je `a:b` interakcija (produkt).

**Referenčna kategorija** je prva kategorija (VA, Zgodnja faza, Poslovne). Koeficient za `C(activity_type)[T.NVA]` pove razliko NVA **v primerjavi z VA**, ob enakih ostalih spremenljivkah.

### 2.1 Linearni modeli

Y je `log_waiting`. Modeli so gnezdeni - vsak naslednji doda spremenljivke:
- **M1:** `log_duration` (samo trajanje),
- **M2:** + `errors` + tip aktivnosti,
- **M3:** + faza + skupina vlog + interakcija trajanje × napake.

Model se oceni z **OLS** (metoda najmanjših kvadratov): izbere koeficiente β tako, da je vsota kvadratov napak napovedi (dejanska - napovedana vrednost)² čim manjša.

Statistike v tabeli ([dokumentacija](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.html)):

| Metrika | Pomen | M1 | M2 | M3 |
|---|---|---|---|---|
| R² | delež pojasnjene variance Y | 0,040 | 0,122 | 0,145 |
| prilagojen R² | R² s kaznijo za število prediktorjev | 0,035 | **0,103** | 0,107 |
| F, p(F) | ali je model kot celota boljši od samega povprečja | p = 0,006 | p < 0,001 | p < 0,001 |
| AIC / BIC | kakovost prileganja s kaznijo za kompleksnost - **nižje je boljše** | 565 / 572 | **554 / 570** | 557 / 587 |
| RMSE / MAE | povprečna napaka napovedi (v log enotah) | 1,07 / 0,83 | 1,02 / 0,75 | 1,01 / 0,74 |

**Ključna ugotovitev:** R² vedno naraste, ko dodamo spremenljivko (tudi neuporabno). Zato gledamo prilagojen R², AIC in BIC. M3 ima višji R², a slabši AIC in BIC kot M2 - dodatne spremenljivke ne prinesejo dovolj, da bi upravičile večjo kompleksnost. BIC kaznuje kompleksnost močneje kot AIC.

R² = 0,12 pomeni, da M2 pojasni 12 % variabilnosti čakanja. To je malo, ampak model je še vedno statistično značilen (F-test).

### 2.2 Preverjanje predpostavk linearnih modelov

| Predpostavka | Test | Kaj preverja | Rezultat |
|---|---|---|---|
| Linearnost | Rainbow test | primerja prileganje na sredinskih podatkih in na vseh; če se bistveno razlikuje, odnos ni linearen | izpolnjena (p > 0,05) |
| Normalnost napak napovedi | Shapiro-Wilk | H0: napake napovedi so normalne | **ni** izpolnjena (p < 0,001) |
| Homoskedastičnost | Breusch-Pagan | H0: varianca napak napovedi je konstantna (ni odvisna od X) | izpolnjena |
| Neodvisnost napak napovedi | Durbin-Watson | avtokorelacija zaporednih napak napovedi; okoli 2 = ni avtokorelacije | izpolnjena (1,88-2,00) |
| Multikolinearnost | VIF | koliko je prediktor pojasnjen z ostalimi prediktorji; VIF > 5 je problem | M1, M2 ok; M3 VIF = 8 |
| Vplivne točke | Cookova razdalja > 4/n | koliko bi se model spremenil, če točko odstranimo | 11-14 točk nad mejo |

**Pomen posameznih testov** (povzeto po uradni dokumentaciji statsmodels in SciPy):

- **Rainbow test** ([`linear_rainbow`](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_rainbow.html)) - test linearnosti. H0: prileganje modela na celem vzorcu je enako kot na sredinski podmnožici podatkov (privzeto srednjih 50 %). H1: prileganji se razlikujeta. Ideja: če je odnos linearen, se premica na sredini podatkov prilega enako dobro kot na vseh; pri nelinearnem odnosu se na robovih slabše prilega. Statistika je F. Test ima moč proti različnim oblikam nelinearnosti. Dokumentacija opozarja, da predpostavlja homoskedastične napake napovedi - pri heteroskedastičnosti lahko po krivem zavrne pravilen linearen model.

- **Shapiro-Wilk** ([`scipy.stats.shapiro`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html)) - test normalnosti. H0: podatki (pri nas napake napovedi) izhajajo iz normalne porazdelitve. Statistika W je med 0 in 1; bližje kot je 1, bolj so podatki normalni. Majhen p pomeni, da normalnost zavrnemo.

- **Breusch-Pagan** ([`het_breuschpagan`](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_breuschpagan.html)) - test heteroskedastičnosti. H0: varianca napak napovedi ni odvisna od pojasnjevalnih spremenljivk X (homoskedastičnost). Izvede pomožno regresijo kvadratov napak napovedi na X; če X pojasni del variance napak napovedi, je varianca odvisna od X. Vrne LM statistiko (Lagrangeev multiplikator, χ²) in F statistiko s p-vrednostma; mi uporabljamo LM. Privzeto se uporabi Koenkerjeva (robustna) različica, ki ne predpostavlja normalnih napak napovedi - to je pri nas pomembno, ker napake napovedi niso normalne. Dokumentacija omenja, da LM pri majhnih vzorcih lahko pretirava z značilnostjo, takrat je F primernejša.

- **Durbin-Watson** ([`durbin_watson`](https://www.statsmodels.org/stable/generated/statsmodels.stats.stattools.durbin_watson.html)) - test avtokorelacije napak napovedi. H0: ni serijske korelacije med zaporednimi napakami napovedi. Statistika je Σ(eₜ - eₜ₋₁)² / Σeₜ² ≈ 2(1 - r), kjer je r avtokorelacija napak napovedi. Vedno je med 0 in 4: 2 = ni avtokorelacije, bližje 0 = pozitivna, bližje 4 = negativna avtokorelacija. Funkcija ne vrne p-vrednosti, zato uporabimo pravilo 1,5-2,5. Test je smiseln le, če je vrstni red vrstic v podatkih pomenljiv (npr. časovni).

- **VIF** ([`variance_inflation_factor`](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.variance_inflation_factor.html)) - mera multikolinearnosti. Pove, kolikokrat se poveča varianca ocene koeficienta zaradi povezanosti prediktorja z ostalimi prediktorji. Izračuna se kot VIF = 1 / (1 - R²ⱼ), kjer je R²ⱼ iz regresije j-tega prediktorja na vse ostale. VIF = 1 pomeni nič kolinearnosti. Dokumentacija priporoča, da je pri VIF > 5 spremenljivka močno kolinearna z ostalimi in imajo ocene parametrov velike standardne napake. Ni statistični test (ni p-vrednosti).

- **Cookova razdalja** ([`OLSInfluence.cooks_distance`](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.cooks_distance.html)) - mera vpliva posamezne točke. Meri, koliko bi se spremenile napovedi (vsi koeficienti hkrati), če bi to opazovanje odstranili iz modela. Združuje velikost napake napovedi in vzvod (leverage - kako nenavadne so vrednosti X te točke). Ni statistični test; meja 4/n je pogosto pravilo, D > 1 pa velja za zelo vplivno točko.

**Homoskedastičnost in heteroskedastičnost** (grško *homo* = enak, *hetero* = različen, *skedasis* = razpršenost):
- **Homoskedastičnost** pomeni, da je razpršenost napak napovedi enaka pri vseh vrednostih X oziroma napovedi. Model se pri kratkih in dolgih korakih zmoti približno enako. To je predpostavka linearne regresije.
- **Heteroskedastičnost** pomeni, da se razpršenost napak napovedi sistematično spreminja, npr. pri majhnih napovedih je majhna, pri velikih pa velika. Na grafu napak napovedi proti napovedanim vrednostim jo prepoznamo po obliki lijaka.
- **Zakaj je pomembno:** pri heteroskedastičnosti koeficienti β ostanejo nepristranski, standardne napake (SE) pa so napačne, zato so napačni tudi t, p-vrednosti in intervali zaupanja.
- **Pri nas:** če bi čakanje modelirali v urah, bi bila napaka pri dolgih korakih veliko večja kot pri kratkih (heteroskedastičnost). Logaritmiranje to izenači. Breusch-Pagan da p ≈ 0,6 pri vseh treh modelih, zato je homoskedastičnost izpolnjena. Cluster-robustne SE so poleg tega robustne tudi na heteroskedastičnost.

**Kako brati p-vrednost pri testih predpostavk:** H0 je vedno "predpostavka drži". Če je p >= 0,05, H0 ne zavrnemo - predpostavka je izpolnjena. To je obratno kot pri koeficientih, kjer si želimo majhen p.

**Katere napake napovedi se testirajo pri normalnosti?** Napake napovedi linearnih modelov M1, M2 in M3, za vsak model posebej. V statistiki se imenujejo **napake napovedi** (angl. residuals), tako so poimenovane tudi v tabelah notebooka ("Normalnost napak napovedi"), v kodi pa `model.resid`. Za vsakega od 189 korakov model napove `log_waiting`, napaka napovedi pa je:

**napaka napovedi = dejanski `log_waiting` - napovedani `log_waiting`**

Dobimo 189 števil, eno za vsak korak. Shapiro-Wilk preveri, ali so ta števila normalno porazdeljena, torej ali bi histogram napak napovedi dal zvonasto krivuljo, simetrično okoli 0.

**Pozor:** predpostavka ne zahteva, da je Y (čakanje) normalno porazdeljen. Normalne morajo biti napake napovedi modela. To je pogosto vprašanje na zagovoru.

**Zakaj normalnost ni izpolnjena?** Napake napovedi tvorijo dve "skupini":
1. **Koraki brez čakanja (55 %):** dejansko je 0, model pa napove npr. 0,5 ali 1,0. Napaka napovedi je 0 - napoved, torej vedno negativna. Na levi se nabere kopica negativnih napak napovedi, na grafu napak napovedi pa se zato vidi ravna diagonalna črta točk.
2. **Koraki z zelo dolgim čakanjem:** dejansko je npr. 4,6 (96 h), model pa napove okoli 1. Napaka napovedi je velika in pozitivna, zato nastane dolg rep v desno.

Porazdelitev zato ni zvonasta, ampak asimetrična (p < 0,001). Enako se vidi na Q-Q grafu, kjer točke odstopajo od diagonale, posebej na repih. Tega ne odpravi nobena transformacija, ker ničle ostanejo na enem mestu.

**Je to problem?** Ne velik. Normalnost napak napovedi ne vpliva na same koeficiente β, ti ostanejo nepristranski. Vpliva na p-vrednosti in intervale zaupanja, ker t-test predpostavlja normalne napake. Pri n = 189 zaradi centralnega limitnega izreka ocene β ostanejo približno normalne, zato so p-vrednosti še vedno približno pravilne. Previdni smo samo pri p-vrednostih blizu 0,05 (npr. `errors`, p = 0,026).

**Za zagovor:** "To so razlike med dejanskim in napovedanim logaritmiranim čakanjem za vsak korak. Niso normalne, ker ima več kot polovica korakov čakanje 0, kar da kopico negativnih napak napovedi, nekaj korakov pa ima ekstremno čakanje, kar da dolg pozitiven rep. Pri 189 opazovanjih to ne pokvari ocen koeficientov, p-vrednosti pa jemljemo bolj previdno."

**Cookova razdalja:** meja 4/n = 4/189 ≈ 0,021 je zelo stroga. Največja Cookova razdalja je pod 0,1, kar je daleč od pogosto uporabljene meje 1. Te točke so realni koraki iz posebnih scenarijev (stranka v krizi, izpad okolja), niso napake v podatkih, zato jih nismo odstranili.

**Diagnostični grafi** (4 grafi za vsak model):
1. napake napovedi vs napovedane vrednosti - iščemo enakomeren pas brez vzorca (linearnost, homoskedastičnost),
2. Q-Q graf - če so napake napovedi normalne, ležijo na diagonali; pri nas odstopajo na repih,
3. scale-location - razpršenost napak napovedi skozi napovedi (homoskedastičnost); na osi y je √|standardizirana napaka|: abs odstrani predznak, da gledamo samo velikost napake (če bi bila prisotna heteroskedastičnost, bi se lijak spremenil v naraščajoč trend), koren pa stisne velike vrednosti, da nekaj ekstremnih točk ne zakrije vzorca. Vodoraven pas pomeni konstantno varianco; pri nas je pas približno vodoraven, zato heteroskedastičnosti ni,
4. Cookova razdalja - vplivne točke.

**Q-Q graf** (quantile-quantile, graf kvantil-kvantil) je vizualni test normalnosti. Primerja porazdelitev naših napak napovedi s teoretično normalno porazdelitvijo. Kvantil je vrednost, pod katero leži določen delež podatkov (npr. mediana = 50 % kvantil).

Kako nastane (v kodi `sm.qqplot(std_resid, line="45")`):
1. 189 standardiziranih napak napovedi uredimo po velikosti,
2. za vsako izračunamo, kje bi bila na istem mestu pri idealni normalni porazdelitvi (najmanjša od 189 okoli -2,6, mediana 0, največja okoli +2,6),
3. os x = teoretični kvantili (kje bi točka bila pri normalni porazdelitvi), os y = dejanske standardizirane napake napovedi. Črta je diagonala y = x.

| Oblika | Pomen |
|---|---|
| točke na diagonali | napake napovedi so normalne |
| desni konec nad diagonalo | dolg desni rep (nekaj zelo velikih pozitivnih napak) |
| levi konec pod diagonalo | dolg levi rep |
| oblika črke S | debeli repi (več ekstremnih vrednosti kot pri normalni) |
| oblika loka | asimetrična porazdelitev |
| vodoravne stopnice | veliko enakih vrednosti |

**Pri nas** točke na sredini približno sledijo diagonali, na repih pa odstopajo:
- desni konec je nad diagonalo - koraki z ekstremnim čakanjem (npr. 96 h), kjer model močno podceni,
- levi del - kopica negativnih napak pri korakih brez čakanja (55 %), ki so zgoščene na enem delu in odstopajo od črte.

To se ujema s Shapiro-Wilkom (p < 0,001).

**Zakaj Q-Q graf in ne samo test?** Shapiro-Wilk da samo odgovor da/ne in pri velikem vzorcu zavrne normalnost že pri majhnih odstopanjih. Q-Q graf pokaže, kje in kako odstopanje nastane - pri nas na repih in zaradi ničel, ne v celotni porazdelitvi. Zato se uporabljata skupaj.

**Za zagovor:** "Q-Q graf primerja kvantile naših napak napovedi s kvantili normalne porazdelitve. Če so napake normalne, ležijo točke na diagonali. Pri nas na sredini sledijo diagonali, na repih pa odstopajo zaradi korakov brez čakanja in nekaj ekstremnih čakanj, kar potrdi tudi Shapiro-Wilk."

**VIF pri M3:** visok je pri `errors` (6,3) in `log_duration:errors` (8,1). To je pričakovano, ker je interakcija produkt teh dveh spremenljivk in je z njima seveda povezana. To je še en razlog, da M3 ni boljši.

**Cluster-robustne standardne napake:** koraki iste iteracije (istega projekta) niso popolnoma neodvisni - če je projekt problematičen, imajo vsi koraki več čakanja. Navaden OLS to ignorira in lahko podceni standardne napake. Cluster-robustne SE dovolijo, da so napake napovedi znotraj iteracije korelirane (21 skupin). Rezultat: koeficienti M2 ostanejo značilni (`log_duration`, `errors`, NVA so vsi p < 0,05), zato so ugotovitve zanesljive.

### 2.3 Logistični modeli

Y je `has_errors_bin` (0/1). Linearna regresija tu ni primerna, ker bi lahko napovedala verjetnost pod 0 ali nad 1. Logistična regresija modelira **logit** (logaritem obetov):

log(p / (1 - p)) = β0 + β1·x1 + ...

in to pretvori nazaj v verjetnost med 0 in 1 (S-krivulja). Koeficienti se ocenijo z metodo največjega verjetja (maximum likelihood).

- **M4:** `log_duration + log_waiting` - ali so napake povezane s časom,
- **M5:** + tip aktivnosti.

Statistike:

| Metrika | Pomen | M4 | M5 |
|---|---|---|---|
| pseudo-R² (McFadden) | 1 - LL(model) / LL(prazen model); vrednosti 0,2-0,4 že pomenijo zelo dobro prileganje | 0,021 | 0,107 |
| LR χ², p | test razmerja verjetij: ali je model boljši od modela brez prediktorjev | p = 0,079 (ni značilen) | p < 0,001 |
| AIC / BIC | nižje je boljše | 243 / 253 | **226 / 242** |
| AUC | verjetnost, da model naključnemu koraku z napako da višjo verjetnost kot naključnemu koraku brez napake; 0,5 = met kovanca, 1 = popolno | 0,605 | 0,688 |
| Točnost | delež pravilno razvrščenih (prag 0,5) | 0,656 | 0,720 |
| Brier | povprečna kvadratna napaka verjetnosti; nižje je boljše | 0,218 | 0,193 |

M4 kot celota ni značilen - trajanje in čakanje ne napovesta napak.

**Navzkrižna tabela** napak po korakih pokaže, da imata zbiranje zahtev (1/21) in nalaganje na testno okolje (9/21) zelo malo napak. Oba sta NNVA, zato tip aktivnosti v M5 pomaga.

**Predpostavke logistične regresije** (normalnost in homoskedastičnost tu **ne** veljata kot predpostavki):

| Predpostavka | Test | Pomen |
|---|---|---|
| Linearnost logita | Box-Tidwell | zvezni X naj bodo linearno povezani z logitom (ne z verjetnostjo); doda se člen x·ln(x) - če je značilen, odnos ni linearen |
| Prileganje | Hosmer-Lemeshow | korake razdeli v 10 skupin po napovedani verjetnosti in primerja napovedano in dejansko število napak; p > 0,05 = dobro ujemanje |
| Velikost vzorca | EPV (events per variable) | št. primerov v manjšem razredu / št. prediktorjev naj bo >= 10; pri M5: 64 / 4 = 16 |
| Multikolinearnost | VIF | < 5 |
| Vplivne točke | Cookova razdalja | max < 1 |
| Neodvisnost | zasnova | koraki iste iteracije so povezani - zato cluster-robustne SE |

Vse predpostavke so izpolnjene razen neodvisnosti. S cluster-robustnimi SE NNVA ni več značilen (p = 0,09). Ta učinek je torej manj zanesljiv - na zagovoru to pošteno povej.

### 2.4 Ordinalni model

Y je `waiting_level` z naravnim vrstnim redom Brez < Zmerno < Visoko.

**Zakaj ne linearna ali multinomska regresija?**
- linearna bi kategorije obravnavala kot števila 0, 1, 2 in predpostavila, da je razmik med njimi enak,
- multinomska bi ignorirala vrstni red in ocenila veliko več parametrov.

**Proportional odds model** (ordinalna logistična regresija): oceni **en** nabor koeficientov β in dva **praga** (θ). Model gleda kumulativne verjetnosti:
- P(Y > Brez) - ali je vsaj nekaj čakanja,
- P(Y > Zmerno) - ali je čakanje visoko.

**Predpostavka sorazmernih obetov:** učinek prediktorja je pri obeh pragovih enak (isti β). Preverimo jo s testom, podobnim Brantovemu: ločeno ocenimo dva binarna logita (Y > Brez, Y > Zmerno) in z z-testom preverimo, ali se koeficienta značilno razlikujeta.

**Zakaj trajanje ni v modelu?** `waiting_level` je izračunan iz `waiting / (duration + waiting)`, torej trajanje že nastopa v Y (daljši korak pri istem čakanju pomeni manjši delež). Ko smo ga poskusili dodati, je bil koeficient pri enem pragu pozitiven in pri drugem negativen, kar krši predpostavko sorazmernih obetov.

Statistike M6: pseudo-R² = 0,067, LR test p < 0,001 (model je značilen), točnost 0,598. Najpogostejša kategorija predstavlja 55 %, zato je izboljšanje skromno.

Predpostavke: sorazmerni obeti izpolnjeni (najmanjši p = 0,18), velikost vzorca (40 v najmanjši kategoriji / 4 prediktorje = 10), VIF < 5, ordinalnost Y po zasnovi. Neodvisnost spet ni povsem izpolnjena zaradi iteracij.

---

## 3 Predstavitev posameznih modelov

### 3.1 Linearna regresija

Stolpci tabele koeficientov:
- **β** - nestandardiziran koeficient: za koliko se spremeni `log_waiting`, ko se X poveča za 1, ob nespremenjenih ostalih X,
- **β (std)** - standardiziran koeficient = β · SD(x) / SD(y); pove, za koliko SD se spremeni Y, ko se X spremeni za 1 SD. Uporablja se za primerjavo moči prediktorjev, ki imajo različne enote,
- **SE** - standardna napaka (negotovost ocene β),
- **t = β / SE**, **p** - test H0: β = 0; p < 0,05 pomeni, da je prediktor značilen,
- **95 % IZ** - interval zaupanja; če ne vsebuje 0, je koeficient značilen,
- **Učinek (%) = 100 · (e^β - 1)** - ker je Y logaritmiran, je učinek relativen (v %).

**Kako se bere učinek pri log-Y:** Y = log(čakanje + 1). Če se X poveča za 1, se (čakanje + 1) pomnoži z e^β. Pri `errors` v M2: β = 0,149, e^0,149 = 1,16, torej **vsaka dodatna napaka poveča čakanje (+1 h) za ~16 %**.

**Pri log-log (log_duration):** povečanje `log_duration` za 1 pomeni, da se (trajanje + 1) pomnoži z e ≈ 2,7. V M2: β = 0,382, e^0,382 = 1,47, torej **2,7-krat daljši korak ima ~47 % več čakanja**. To je v bistvu elastičnost: 1 % daljši korak, ~0,38 % več čakanja.

**Pri dummy spremenljivki:** NVA β = 0,717, e^0,717 = 2,05, torej **NVA koraki imajo ~2-krat več čakanja kot VA**, pri enakem trajanju in številu napak.

**Intercept** v log-modelu nima velikega praktičnega pomena (napoved pri `log_duration` = 0, 0 napakah in VA koraku).

**M1:** samo trajanje, β = 0,234, značilen, a R² le 4 %.

**M2 (izbrani):**

| Prediktor | β | p | Pomen |
|---|---|---|---|
| log_duration | 0,382 | 0,001 | daljši koraki - več čakanja |
| errors | 0,149 | 0,026 | +1 napaka - ~16 % več čakanja |
| NVA | 0,717 | 0,005 | ~2-krat več čakanja kot VA |
| NNVA | 0,537 | 0,063 | ni značilno |

Zanimivo: β za trajanje se iz M1 (0,23) v M2 poveča na 0,38. Ko kontroliramo tip aktivnosti, se učinek trajanja bolj pokaže (VA koraki so dolgi, a imajo malo čakanja - to je prej "zakrilo" povezavo).

**M3:** napake niso več značilne, ker se njihov učinek razdeli med glavni učinek in interakcijo (ki sama ni značilna, p = 0,63), zraven pa je še multikolinearnost. Značilna je `role_group`: izvedbene vloge imajo ~38 % manj čakanja kot poslovne (vodja, stranka) - verjetno zato, ker čakanje na stranko pride na korake, ki jih izvajajo poslovne vloge. Faza ni značilna.

### 3.2 Logistična regresija

Stolpci:
- **β** - sprememba logita (log-obetov),
- **OR = e^β** - razmerje obetov (odds ratio): kolikokrat se spremenijo obeti za napako, ko se X poveča za 1. OR > 1 pomeni večje obete, OR < 1 manjše, OR = 1 ni učinka,
- **SE**, **Wald = (β / SE)²**, **p** - Waldov test H0: β = 0 (porazdelitev χ² z 1 df),
- **IZ za OR** - če vsebuje 1, ni značilno.

**Obeti ≠ verjetnost:** obeti = p / (1 - p). Pri p = 0,8 so obeti 4 (4 proti 1). OR 0,25 pomeni, da so obeti 4-krat manjši, ne pa nujno, da je verjetnost 4-krat manjša.

**M4:** nič ni značilno - trajanje in čakanje ne napovesta, ali bo na koraku napaka.

**M5:** značilen je samo NNVA: OR = 0,25 (p = 0,026), torej imajo NNVA koraki ~4-krat manjše obete za napako kot VA. To so zbiranje zahtev in nalaganje na testno okolje, kjer se napake redko odkrijejo. NVA ni značilen. Ko je v modelu tip aktivnosti, trajanje ni več pomembno - tip aktivnosti in trajanje sta delno povezana.

### 3.3 Ordinalna regresija

Stolpci: β, SE, p, OR = e^β. Ordinalni model **nima intercepta** - namesto njega ima dva praga.

- **errors:** β = 0,269, OR = 1,31 (p = 0,028) - vsaka napaka poveča obete za **višjo** stopnjo čakanja (Brez → Zmerno ali Zmerno → Visoko) za ~31 %,
- **NVA:** OR = 2,1 (p = 0,045) - NVA koraki imajo ~2-krat večje obete za višjo stopnjo čakanja kot VA,
- **NNVA:** ni značilno,
- **Izvedbene vloge:** OR = 0,51, p = 0,08 - nakazuje manj čakanja, a ni značilno.

**Pragovi** (0,232 in 1,479) so meje na latentni (skriti) lestvici "nagnjenosti k čakanju". Korak, ki ima vrednost Xβ pod prvim pragom, najverjetneje pade v "Brez", nad drugim pa v "Visoko". Sami po sebi nimajo praktične interpretacije, potrebni so za izračun verjetnosti kategorij.

**Skladnost:** ordinalni model potrdi rezultate M2 - napake in NVA koraki pomenijo več čakanja. To, da dva različna modela pokažeta isto smer, je dober argument na zagovoru.

---

## 4 Primerjava modelov

**Pomembno:** modele primerjamo **samo znotraj istega tipa**. AIC in R² sta odvisna od Y in metode ocenjevanja, zato M2 (linearni) in M5 (logistični) ne moremo primerjati po AIC - napovedujeta različni stvari.

Kriteriji v primerjalni tabeli:
- **R² / pseudo-R²** - prileganje na učnih podatkih,
- **AIC / BIC** - prileganje s kaznijo za kompleksnost,
- **RMSE / MAE / AUC** - napovedna napaka oz. moč na učnih podatkih,
- **CV** - napovedna moč na podatkih, ki jih model ni videl (najpomembnejše).

Sklepi:
- **Linearni:** M2 je najboljši - najnižji AIC, najnižji RMSE v CV, najvišji R² (OOF). M3 ima najvišji R², a je slabši pri AIC, BIC in CV → **preprileganje** (overfitting): model se nauči šuma v učnih podatkih, ki se ne posploši na nove.
- **Logistični:** M5 je boljši od M4 (nižji AIC, višji AUC), a v CV AUC pade z 0,69 na 0,60 - šibka napovedna moč.
- **Ordinalni:** M6 je značilen, a točnost 0,57 v CV je le malo nad 0,55 (vedno ugibaj "Brez").

Stolpični graf prikazuje povprečje CV metrike ± SD za vsak tip modela.

---

## 5 Križna validacija (10-fold CV)

**Postopek:** podatke naključno razdelimo na 10 delov (foldov) po ~19 korakov. Model 10-krat naučimo na 9 delih in testiramo na 10. delu, ki ga ni videl. Dobimo 10 vrednosti vsake metrike in izračunamo povprečje in SD.

**Zakaj CV?** Metrike na učnih podatkih (R², AUC) so preveč optimistične, ker je model prilagojen prav tem podatkom. CV oceni, kako dobro bi model deloval na novih projektih.

**Stratifikacija:** pri logističnih in ordinalnih modelih je v vsakem delu približno enak delež kategorij kot v celotnih podatkih (`StratifiedKFold`). Brez tega bi lahko nek del imel skoraj same korake z napako in metrika (npr. AUC) bi bila nezanesljiva. Uporabimo fiksen `seed`, da so rezultati ponovljivi in da so vsi modeli testirani na istih delih.

**Zakaj je R² po delih negativen?** R² v testnem delu se računa glede na povprečje tega dela (~19 točk). Negativen R² pomeni, da je model na tem delu slabši kot povprečje testnega dela. Pri tako majhnih delih je to pogosto, sploh če pride v del nekaj ekstremnih čakanj. Zato izračunamo še **R² (OOF)** (out-of-fold): zberemo vse napovedi iz testnih delov (vsak korak je napovedan natanko enkrat, z modelom, ki ga ni videl) in izračunamo en R² na vseh 189 točkah. M2: 0,062, M3: 0,033, M1: 0,013.

**Boxploti:** prikazujejo porazdelitev metrike čez 10 delov - črta je mediana, škatla je med 1. in 3. kvartilom, ročaji so razpon. Ožja škatla = stabilnejši model. M4 ima AUC od 0,26 do 0,90 (zelo nestabilen), M5 precej ožje.

---

## 6 Grafi za izbrani model (M2)

**Zakaj M2:** najnižji AIC, najboljši CV (RMSE, R² OOF), vsi glavni prediktorji značilni, predpostavke (razen normalnosti) izpolnjene, VIF < 5. Je tudi dovolj preprost za razlago.

**Dejanske vs napovedane vrednosti:** če bi bil model popoln, bi vse točke ležale na diagonali. Napovedi so le med 0 in 1,8, dejanske vrednosti pa gredo do 4,6 - model ne ujame zelo dolgih čakanj (ki so posledica zunanjih dogodkov). Spodnja vodoravna vrsta točk so koraki z 0 čakanja, za katere model vseeno napove nekaj čakanja.

**Napake napovedi (diagnostika):** enakomeren pas okoli 0 brez lijaka → homoskedastičnost je ok. Asimetrija napak napovedi je posledica ničel (glej 2.2).

**Pomembnost spremenljivk:** graf standardiziranih β z intervali zaupanja. Največji vpliv imata NVA in trajanje (std. β ≈ 0,33), nato napake (0,17). Pri NNVA interval seka 0 → ni značilno. Standardizirane β uporabimo, ker imajo spremenljivke različne enote (log ur, število napak, 0/1) in surovih β ne moremo neposredno primerjati.

**CV boxplot za M2:** RMSE med deli od 0,64 do 1,43. Napaka je odvisna od tega, ali so v testnem delu koraki z ekstremnim čakanjem. Model je zmerno stabilen.

---

## 7 Zaključek

**Ugotovitve (Analyze):**
- na čakanje vplivajo trajanje koraka, NVA tip koraka (~2-krat več čakanja) in napake (~16 % več na napako),
- napake so odvisne predvsem od tipa aktivnosti (NNVA koraki jih skoraj nimajo), ne od časa,
- ordinalni model potrdi: več napak in NVA → višja stopnja čakanja,
- smer vplivov je stabilna tudi s cluster-robustnimi SE.

**Omejitve:**
- modeli pojasnijo malo (M2 R² = 12 %, v CV ~6 %),
- glavni razlog: največja čakanja povzročijo zunanji dogodki (scenariji 11-21: bolezen, neodzivna stranka, izpad okolja), ki jih v bazi nimamo kot spremenljivke,
- majhen vzorec (21 iteracij), koraki znotraj iteracije niso neodvisni, napake napovedi niso normalne.

**Improve (DMAIC):**
- manj napak: zgodnejši pregledi kode, avtomatski testi, jasnejše zahteve → manj ponovnega dela in manj čakanja,
- skrajšati NVA korake: hitrejši pregledi, manj ponovnega testiranja,
- dolge razvojne korake razbiti na manjše dele,
- zmanjšati zunanja tveganja: nadomestni ljudje, dogovorjen odzivni čas stranke, stabilno testno okolje.

**Control:** po uvedbi ukrepov ponovno zbrati podatke in z istimi modeli preveriti, ali se je čakanje zmanjšalo.

---

## Pogosta vprašanja na zagovoru

**Zakaj OLS?** Je standardna metoda za linearno regresijo z zvezno ciljno spremenljivko. Ob izpolnjenih predpostavkah daje najboljše nepristranske linearne ocene (Gauss-Markov), koeficienti so enostavni za interpretacijo.

**Kaj je razlika med R² in prilagojenim R²?** R² vedno naraste z dodajanjem prediktorjev. Prilagojeni R² ga kaznuje s številom prediktorjev in se lahko tudi zmanjša, če nova spremenljivka ne prinese dovolj.

**AIC vs BIC?** Oba merita prileganje s kaznijo za število parametrov, BIC kaznuje močneje (z ln(n) namesto 2), zato izbira preprostejše modele. Nižja vrednost je boljša. Primerjamo ju lahko samo med modeli z istim Y.

**Kaj je p-vrednost?** Verjetnost, da bi dobili tak (ali bolj ekstremen) rezultat, če bi bila H0 resnična (β = 0). p < 0,05 → H0 zavrnemo, prediktor je značilen.

**Zakaj je R² tako nizek in je model sploh uporaben?** Za razlago (katere spremenljivke vplivajo in v katero smer) je uporaben, ker so koeficienti značilni in stabilni. Za natančno napovedovanje čakanja ni, ker manjkajo spremenljivke o zunanjih dogodkih. V Six Sigma nas v fazi Analyze zanimajo predvsem vzroki.

**Kaj je dummy spremenljivka?** Kategorično spremenljivko s k kategorijami pretvorimo v k - 1 spremenljivk 0/1. Ena kategorija (referenčna) nima svoje spremenljivke, ostale se primerjajo z njo. Če bi vključili vse k, bi bile popolnoma kolinearne z interceptom (dummy trap).

**Kaj je interakcija?** Učinek ene spremenljivke je odvisen od vrednosti druge. `log_duration:errors` bi pomenil, da napake pri dolgih korakih povzročijo več čakanja kot pri kratkih. Pri nas ni značilna.

**Kaj je preprileganje?** Model se preveč prilagodi učnim podatkom (vključno s šumom) in slabše napoveduje nove podatke. Prepoznamo ga po tem, da je na učnih podatkih boljši, v CV pa slabši (M3).

**Zakaj ne odstranimo osamelcev?** So realni koraki iz posebnih scenarijev, ne napake pri vnosu. Prav ti scenariji so del procesa, ki ga želimo izboljšati. Cookove razdalje so tudi vse majhne (< 0,1).

**Zakaj logistična regresija za napake in ne linearna?** Y je binaren (0/1). Linearna bi lahko napovedala vrednosti izven [0, 1] in kršila predpostavke (napake napovedi ne morejo biti normalne ali homoskedastične).

**Razlika med logit in ordinal?** Logistična napoveduje 2 kategoriji, ordinalna več kategorij z vrstnim redom - z enim naborom β in več pragovi.

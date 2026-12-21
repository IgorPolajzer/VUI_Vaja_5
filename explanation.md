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

### 1.4 Ciljne spremenljivke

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

**Intercept** (presečišče, konstanta, β0) je vrednost, ki jo model napove, ko so **vsi prediktorji enaki 0** in so kategorične spremenljivke na **referenčni kategoriji**. Pri premici y = β0 + β1·x je to točka, kjer premica seka os y (pri x = 0).

- **M2 (linearni):** β0 = -0,612 je napovedani `log_waiting` za VA korak s trajanjem 0 h in 0 napakami. Nazaj v ure: e^-0,612 - 1 ≈ -0,46 h, torej negativno čakanje, kar nima smisla. Korak s trajanjem 0 h v praksi ne obstaja, zato je intercept ekstrapolacija izven podatkov in ga ne interpretiramo - samo "postavi premico na pravo višino".
- **M5 (logistični):** β0 = 0,953 je logit za VA korak s trajanjem 0 in čakanjem 0. V verjetnost: p = 1 / (1 + e^-0,953) ≈ 0,72. To je izhodišče, ki ga ostali koeficienti (OR) povečujejo ali zmanjšujejo.
- **M6 (ordinalni):** intercepta ni. Njegovo vlogo prevzameta pragova (0,232 in 1,479), ki postavljata meje med kategorijami; en sam intercept bi bil s pragovi odveč, zato ga OrderedModel ne dovoli.

**Zakaj ga obdržimo, čeprav pogosto ni značilen** (npr. M2: p = 0,109)? Test intercepta preverja H0: β0 = 0, torej "napoved pri vseh X = 0 je točno 0", kar ni zanimivo vprašanje. Brez intercepta bi morala premica iti skozi izhodišče (0, 0), kar bi popačilo vse ostale koeficiente. Zato značilnosti intercepta (tudi v tabelah s cluster-robustnimi SE) ne interpretiramo, pomembni so samo prediktorji.

**Povezava z referenčno kategorijo:** intercept vsebuje referenčno kategorijo. Intercept je napoved za VA korak, intercept + β(NVA) je napoved za NVA korak (pri enakih ostalih X), β(NVA) = 0,717 pa je torej razlika med NVA in VA.

**Za zagovor:** "Intercept je napoved modela, ko so vsi prediktorji 0 in so kategorične spremenljivke na referenčni kategoriji. Pri nas nima praktičnega pomena, ker korak s trajanjem 0 ne obstaja, je pa potreben, da je premica na pravi višini. Njegove značilnosti zato ne interpretiramo."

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

#### Osnovni pojmi

**Napaka napovedi** (v statistiki **ostanek**, angl. residual) je razlika med dejansko in napovedano vrednostjo. V tabelah in grafih notebooka se imenuje "ostanek", v kodi pa `model.resid`. Za vsakega od 189 korakov model napove `log_waiting`, zato dobimo 189 napak napovedi, posebej za vsak model (M1, M2, M3):

**napaka napovedi = dejanski `log_waiting` - napovedani `log_waiting`**

Pozitivna napaka pomeni, da je model podcenil, negativna pa, da je precenil. Večina predpostavk linearne regresije se nanaša prav na napake napovedi, ne na Y.

**Kako brati p-vrednost pri testih predpostavk:** H0 je vedno "predpostavka drži". Če je p >= 0,05, H0 ne zavrnemo - predpostavka je izpolnjena. To je obratno kot pri koeficientih, kjer si želimo majhen p.

#### Povzetek

| Predpostavka | Test / mera | Kaj preverja | Rezultat |
|---|---|---|---|
| Linearnost povprečnega odziva | Rainbow test | ali se premica na sredini podatkov prilega enako kot na vseh | izpolnjena (p > 0,05) |
| Konstantna varianca napak | Breusch-Pagan, scale-location graf | H0: varianca napak napovedi je konstantna | izpolnjena (p ≈ 0,6) |
| Neodvisnost napak | Durbin-Watson | avtokorelacija zaporednih napak napovedi | izpolnjena (1,88-2,00) |
| Približna normalnost napak | Shapiro-Wilk, Q-Q graf | H0: napake napovedi so normalne | **ni** izpolnjena (p < 0,001) |
| Kolinearnost | VIF | koliko je prediktor pojasnjen z ostalimi prediktorji | M1, M2 ok; M3 VIF = 8 |
| Vplivne točke: studentizirani ostanki | \|r\| > 3 | osamelci v Y (nenavadno velika napaka napovedi) | 4-5 točk, izpolnjena |
| Vplivne točke: vzvod | h > 2p/n | nenavadne kombinacije X | M1 17 točk (ne), M2 9, M3 3 (da) |
| Vplivne točke: Cook | D > 4/n | koliko bi se model spremenil, če točko odstranimo | 11-14 točk nad 4/n, vse D < 0,1 |

Vrstni red in imena predpostavk sledijo prosojnici s predavanj.

Opisi testov so povzeti po uradni dokumentaciji statsmodels in SciPy.

**Diagnostični grafi** (4 grafi za vsak model, funkcija `plot_diagnostics_ols`):
1. napake napovedi vs napovedane vrednosti - linearnost in homoskedastičnost (glej 1. in 3.),
2. Q-Q graf - normalnost (glej 2.),
3. scale-location - homoskedastičnost (glej 3.),
4. Cookova razdalja - vplivne točke (glej 6.).

#### 1. Linearnost

**Pomen:** odnos med X in Y je premočrten. Na grafu napak napovedi proti napovedanim vrednostim iščemo enakomeren pas okoli 0 brez vzorca (npr. brez krivulje).

**Test - Rainbow** ([`linear_rainbow`](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.linear_rainbow.html)): H0: prileganje modela na celem vzorcu je enako kot na sredinski podmnožici podatkov (privzeto srednjih 50 %). H1: prileganji se razlikujeta. Če je odnos linearen, se premica na sredini podatkov prilega enako dobro kot na vseh; pri nelinearnem odnosu se na robovih slabše prilega. Statistika je F. Test ima moč proti različnim oblikam nelinearnosti. Dokumentacija opozarja, da predpostavlja homoskedastične napake napovedi - pri heteroskedastičnosti lahko po krivem zavrne pravilen linearen model.

**Pri nas:** p > 0,05 pri vseh treh modelih, linearnost je izpolnjena.

#### 2. Normalnost napak napovedi

**Pomen:** napake napovedi so normalno porazdeljene - histogram 189 napak bi dal zvonasto krivuljo, simetrično okoli 0. **Pozor:** predpostavka ne zahteva, da je Y (čakanje) normalno porazdeljen, normalne morajo biti napake napovedi modela. To je pogosto vprašanje na zagovoru.

**Test - Shapiro-Wilk** ([`scipy.stats.shapiro`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html)): H0: podatki (pri nas napake napovedi) izhajajo iz normalne porazdelitve. Statistika W je med 0 in 1; bližje kot je 1, bolj so podatki normalni. Majhen p pomeni, da normalnost zavrnemo.

**Graf - Q-Q graf** (quantile-quantile, graf kvantil-kvantil) je vizualni test normalnosti. Primerja porazdelitev naših napak napovedi s teoretično normalno porazdelitvijo. Kvantil je vrednost, pod katero leži določen delež podatkov (npr. mediana = 50 % kvantil). Nastane tako (v kodi `sm.qqplot(std_resid, line="45")`):
1. 189 standardiziranih napak napovedi uredimo po velikosti,
2. za vsako izračunamo, kje bi bila na istem mestu pri idealni normalni porazdelitvi (najmanjša od 189 okoli -2,6, mediana 0, največja okoli +2,6),
3. os x = teoretični kvantili (kje bi točka bila pri normalni porazdelitvi), os y = dejanske standardizirane napake napovedi. Črta je diagonala y = x.

| Oblika na Q-Q grafu | Pomen |
|---|---|
| točke na diagonali | napake napovedi so normalne |
| desni konec nad diagonalo | dolg desni rep (nekaj zelo velikih pozitivnih napak) |
| levi konec pod diagonalo | dolg levi rep |
| oblika črke S | debeli repi (več ekstremnih vrednosti kot pri normalni) |
| oblika loka | asimetrična porazdelitev |
| vodoravne stopnice | veliko enakih vrednosti |

**Zakaj Q-Q graf in ne samo test?** Shapiro-Wilk da samo odgovor da/ne in pri velikem vzorcu zavrne normalnost že pri majhnih odstopanjih. Q-Q graf pokaže, kje in kako odstopanje nastane. Zato se uporabljata skupaj.

**Pri nas:** normalnost **ni** izpolnjena (p < 0,001). Napake napovedi tvorijo dve "skupini":
1. **Koraki brez čakanja (55 %):** dejansko je 0, model pa napove npr. 0,5 ali 1,0. Napaka napovedi je 0 - napoved, torej vedno negativna. Na levi se nabere kopica negativnih napak, na grafu napak napovedi pa se zato vidi ravna diagonalna črta točk.
2. **Koraki z zelo dolgim čakanjem:** dejansko je npr. 4,6 (96 h), model pa napove okoli 1. Napaka napovedi je velika in pozitivna, zato nastane dolg rep v desno.

Na Q-Q grafu točke na sredini približno sledijo diagonali, na repih pa odstopajo: desni konec je nad diagonalo (ekstremna čakanja, kjer model močno podceni), levi del pa odstopa zaradi zgoščenih negativnih napak pri korakih brez čakanja. Tega ne odpravi nobena transformacija, ker ničle ostanejo na enem mestu.

**Je to problem?** Ne velik. Normalnost ne vpliva na same koeficiente β, ti ostanejo nepristranski. Vpliva na p-vrednosti in intervale zaupanja, ker t-test predpostavlja normalne napake. Pri n = 189 zaradi centralnega limitnega izreka ocene β ostanejo približno normalne, zato so p-vrednosti še vedno približno pravilne. Previdni smo samo pri p-vrednostih blizu 0,05 (npr. `errors`, p = 0,026).

**Za zagovor:** "Normalne morajo biti razlike med dejanskim in napovedanim logaritmiranim čakanjem, ne čakanje samo. Niso normalne, ker ima več kot polovica korakov čakanje 0, kar da kopico negativnih napak, nekaj korakov pa ima ekstremno čakanje, kar da dolg pozitiven rep. To se vidi tudi na Q-Q grafu, kjer točke na repih odstopajo od diagonale. Pri 189 opazovanjih to ne pokvari ocen koeficientov, p-vrednosti pa jemljemo bolj previdno."

#### 3. Homoskedastičnost

**Pomen** (grško *homo* = enak, *hetero* = različen, *skedasis* = razpršenost):
- **Homoskedastičnost** pomeni, da je razpršenost napak napovedi enaka pri vseh vrednostih X oziroma napovedi. Model se pri kratkih in dolgih korakih zmoti približno enako. To je predpostavka linearne regresije.
- **Heteroskedastičnost** pomeni, da se razpršenost napak napovedi sistematično spreminja, npr. pri majhnih napovedih je majhna, pri velikih pa velika. Na grafu napak napovedi proti napovedanim vrednostim jo prepoznamo po obliki lijaka.
- **Zakaj je pomembno:** pri heteroskedastičnosti koeficienti β ostanejo nepristranski, standardne napake (SE) pa so napačne, zato so napačni tudi t, p-vrednosti in intervali zaupanja.

**Test - Breusch-Pagan** ([`het_breuschpagan`](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.het_breuschpagan.html)): H0: varianca napak napovedi ni odvisna od pojasnjevalnih spremenljivk X (homoskedastičnost). Izvede pomožno regresijo kvadratov napak napovedi na X; če X pojasni del variance napak, je varianca odvisna od X. Vrne LM statistiko (Lagrangeev multiplikator, χ²) in F statistiko s p-vrednostma; mi uporabljamo LM. Privzeto se uporabi Koenkerjeva (robustna) različica, ki ne predpostavlja normalnih napak napovedi - to je pri nas pomembno, ker napake niso normalne. Dokumentacija omenja, da LM pri majhnih vzorcih lahko pretirava z značilnostjo, takrat je F primernejša.

**Graf - scale-location:** na osi x so napovedane vrednosti, na osi y √|standardizirana napaka napovedi|. Absolutna vrednost odstrani predznak, da gledamo samo velikost napake (če bi bila prisotna heteroskedastičnost, bi se lijak spremenil v naraščajoč trend), koren pa stisne velike vrednosti, da nekaj ekstremnih točk ne zakrije vzorca. Vodoraven pas pomeni konstantno varianco.

**Pri nas:** Breusch-Pagan da p ≈ 0,6 pri vseh treh modelih, pas na scale-location grafu je približno vodoraven, zato je homoskedastičnost izpolnjena. Če bi čakanje modelirali v urah, bi bila napaka pri dolgih korakih veliko večja kot pri kratkih - logaritmiranje to izenači. Cluster-robustne SE (glej 4.) so poleg tega robustne tudi na heteroskedastičnost.

#### 4. Neodvisnost napak napovedi

**Pomen:** napaka napovedi enega koraka ni povezana z napako drugega koraka.

**Test - Durbin-Watson** ([`durbin_watson`](https://www.statsmodels.org/stable/generated/statsmodels.stats.stattools.durbin_watson.html)): H0: ni serijske korelacije med zaporednimi napakami napovedi. Statistika je Σ(eₜ - eₜ₋₁)² / Σeₜ² ≈ 2(1 - r), kjer je r avtokorelacija napak napovedi. Vedno je med 0 in 4: 2 = ni avtokorelacije, bližje 0 = pozitivna, bližje 4 = negativna avtokorelacija. Funkcija ne vrne p-vrednosti, zato uporabimo pravilo 1,5-2,5. Test je smiseln le, če je vrstni red vrstic v podatkih pomenljiv (npr. časovni).

**Pri nas:** DW je med 1,88 in 2,00, zato avtokorelacije med zaporednimi koraki ni. Vendar koraki iste iteracije (istega projekta) niso popolnoma neodvisni - če je projekt problematičen, imajo vsi koraki več čakanja. Navaden OLS to ignorira in lahko podceni standardne napake.

**Rešitev - cluster-robustne standardne napake:** dovolijo, da so napake napovedi znotraj iteracije korelirane (21 skupin). Rezultat: koeficienti M2 ostanejo značilni (`log_duration`, `errors`, NVA so vsi p < 0,05), zato so ugotovitve zanesljive.

#### 5. Multikolinearnost

**Pomen:** prediktorji med sabo niso močno povezani. Če so, model ne zna ločiti, kateri vpliva na Y - standardne napake so velike in koeficienti nestabilni.

**Mera - VIF** ([`variance_inflation_factor`](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.variance_inflation_factor.html)): pove, kolikokrat se poveča varianca ocene koeficienta zaradi povezanosti prediktorja z ostalimi prediktorji. Izračuna se kot VIF = 1 / (1 - R²ⱼ), kjer je R²ⱼ iz regresije j-tega prediktorja na vse ostale. VIF = 1 pomeni nič kolinearnosti. Dokumentacija priporoča, da je pri VIF > 5 spremenljivka močno kolinearna z ostalimi in imajo ocene parametrov velike standardne napake. Ni statistični test (ni p-vrednosti). V tabeli predpostavk prikažemo največji VIF v modelu.

**Pri nas:** M1 in M2 sta pod 5. Pri M3 je VIF visok pri `errors` (6,3) in `log_duration:errors` (8,1). To je pričakovano, ker je interakcija produkt teh dveh spremenljivk in je z njima seveda povezana. To je še en razlog, da M3 ni boljši.

#### 6. Vplivne točke

**Pomen:** model ni odvisen od posameznih opazovanj. Preverjamo s tremi merami: studentizirani ostanki (osamelci v Y), vzvod (osamelci v X) in Cookova razdalja (oboje skupaj).

**Mera - studentizirani ostanki** ([`OLSInfluence.resid_studentized_external`](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.resid_studentized_external.html)): napaka napovedi, deljena z njeno ocenjeno standardno napako, pri čemer je model ocenjen brez te točke. Vrednost se bere kot "koliko SD je točka od napovedi". |r| > 3 pomeni osamelec - korak, ki ga model zelo slabo napove.

**Mera - vzvod** ([`OLSInfluence.hat_matrix_diag`](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.hat_matrix_diag.html)): h meri, kako daleč so vrednosti X te točke od ostalih (Y se ne upošteva). Povprečni h je p/n (p = število parametrov z interceptom), meja 2p/n pa označi točke z vsaj dvakrat večjim vzvodom od povprečja. Točka z velikim vzvodom lahko "vleče" premico, ni pa nujno vplivna, če leži blizu premice.

**Pri nas (studentizirani ostanki in vzvod):** |r| > 3 imajo 4-5 koraki, to so kratki koraki z zelo dolgim čakanjem (npr. 72-96 h). Vzvod: pri M1 je nad mejo 17 točk, ker ima M1 en sam prediktor (trajanje), zato so vsi zelo kratki in zelo dolgi koraki "nenavadni". Pri M2 in M3 je meja višja (več parametrov), nad njo je 9 oziroma 3 točke. Največji h je 0,07-0,20, kar ni ekstremno.

**Mera - Cookova razdalja** ([`OLSInfluence.cooks_distance`](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.cooks_distance.html)): meri, koliko bi se spremenile napovedi (vsi koeficienti hkrati), če bi to opazovanje odstranili iz modela. Združuje velikost napake napovedi in vzvod (leverage - kako nenavadne so vrednosti X te točke). Ni statistični test; meja 4/n je pogosto pravilo, D > 1 pa velja za zelo vplivno točko.

**Graf:** vsaka navpična črtica je en korak (os x = zaporedna številka 0-188), njena višina je D. Rdeča črtkana črta je meja 4/n. Gledamo, koliko črtic sega nad mejo, kako visoke so najvišje in ali katera izrazito izstopa.

**Pri nas:** meja 4/n = 4/189 ≈ 0,021 je zelo stroga, nad njo je 11-14 točk. Največja Cookova razdalja je pod 0,1, kar je daleč od pogosto uporabljene meje 1, in nobena točka ne izstopa. To so realni koraki z zelo dolgim čakanjem, večinoma iz posebnih scenarijev (stranka v krizi, izpad okolja), in niso napake v podatkih, zato jih nismo odstranili.

### 2.3 Logistični modeli

Y je `has_errors_bin` (0/1). Linearna regresija tu ni primerna, ker bi lahko napovedala verjetnost pod 0 ali nad 1. Logistična regresija modelira **logit** (logaritem obetov):

log(p / (1 - p)) = β0 + β1·x1 + ...

in to pretvori nazaj v verjetnost med 0 in 1 (S-krivulja). Koeficienti se ocenijo z metodo največjega verjetja (maximum likelihood) - izberejo se tisti β, pri katerih so opazovani podatki najbolj verjetni.

- **M4:** `log_duration + log_waiting` - ali so napake povezane s časom,
- **M5:** + tip aktivnosti.

**Funkcija `fit_logit`** deluje enako kot `fit_ols`, le da uporabi [`smf.logit`](https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.Logit.html). Iz formule zgradi matriko X (z dummy spremenljivkami), oceni model z največjim verjetjem, ob podanem `cluster` pa izračuna cluster-robustne SE.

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

#### Predpostavke logistične regresije - osnovni pojmi

Logistična regresija ima **drugačne predpostavke** kot linearna. Normalnost in homoskedastičnost napak napovedi tu **ne** veljata kot predpostavki: Y je 0 ali 1, zato napaka napovedi pri vsakem koraku lahko zavzame samo dve vrednosti (1 - p ali 0 - p) in ne more biti normalna, njena varianca p(1 - p) pa se po definiciji spreminja z verjetnostjo. Durbin-Watsona prav tako ne uporabljamo.

Namesto tega preverimo, ali je pravilna oblika modela (linearnost logita), ali se napovedane verjetnosti ujemajo z dejanskimi (Hosmer-Lemeshow) in ali je dovolj podatkov za število prediktorjev (EPV).

**Kako brati p-vrednost:** enako kot pri 2.2 - H0 je "predpostavka drži", p >= 0,05 pomeni, da je izpolnjena.

#### Povzetek

| Predpostavka | Test / mera | Kaj preverja | Pogoj | M4 | M5 |
|---|---|---|---|---|---|
| Linearnost logita | Box-Tidwell | ali so zvezni X linearno povezani z logitom | p >= 0,05 | izpolnjena (min p = 0,52) | izpolnjena (min p = 0,83) |
| Prileganje modela | Hosmer-Lemeshow | ali se napovedane verjetnosti ujemajo z dejanskimi | p >= 0,05 | izpolnjena (p = 0,93) | izpolnjena (p = 0,51) |
| Velikost vzorca | EPV | dovolj dogodkov na prediktor | EPV >= 10 | izpolnjena (64 / 2 = 32) | izpolnjena (64 / 4 = 16) |
| Multikolinearnost | VIF | povezanost prediktorjev | max VIF < 5 | izpolnjena (1,04) | izpolnjena (3,23) |
| Vplivne točke | Cookova razdalja | vpliv posameznih korakov | max D < 1 | izpolnjena (max D = 0,135; 8 točk nad 4/n) | izpolnjena (max D = 0,073; 12 točk nad 4/n) |
| Neodvisnost opazovanj | zasnova + cluster-robustne SE | koraki iste iteracije so lahko povezani | koraki neodvisni | **ni** izpolnjena (preverjeno s cluster-robustnimi SE) | **ni** izpolnjena (preverjeno s cluster-robustnimi SE) |

#### 1. Linearnost logita

**Pomen:** zvezni prediktorji (`log_duration`, `log_waiting`) morajo biti linearno povezani z **logitom** (log-obeti), ne z verjetnostjo. Odnos med X in verjetnostjo je po definiciji S-krivulja.

**Test - Box-Tidwell** (lastna implementacija v `box_tidwell`): za vsak zvezni X modelu dodamo člen x·ln(x). Ker imata spremenljivki vrednosti 0, uporabimo (x + 1)·ln(x + 1). Če je ta dodatni člen značilen (p < 0,05), odnos z logitom ni linearen - logit se ukrivlja. V tabeli prikažemo najmanjši p med zveznimi prediktorji.

**Pri nas:** najmanjši p je 0,52 (M4) in 0,83 (M5), zato je linearnost logita izpolnjena.

#### 2. Prileganje modela

**Pomen:** napovedane verjetnosti se ujemajo z dejanskim deležem napak. Če model reče "verjetnost napake 70 %", naj ima približno 70 % takih korakov res napako.

**Test - Hosmer-Lemeshow** (lastna implementacija v `hosmer_lemeshow`): korake uredimo po napovedani verjetnosti in jih razdelimo v 10 enako velikih skupin (decilov). V vsaki skupini primerjamo **pričakovano** število napak (vsota napovedanih verjetnosti) z **dejanskim** številom napak. Statistika je vsota (dejansko - pričakovano)² / varianca prek skupin in ima porazdelitev χ² z 10 - 2 = 8 prostostnimi stopnjami. H0: model se dobro prilega.

**Pri nas:** p = 0,93 (M4) in p = 0,51 (M5), zato se napovedi ujemajo z opazovanji. Pozor: dobro prileganje ne pomeni dobre napovedne moči - M4 se prilega, a skoraj nič ne napove (AUC 0,6). Pove samo, da verjetnosti niso sistematično prenizke ali previsoke.

#### 3. Velikost vzorca (EPV)

**Pomen:** logistična regresija potrebuje dovolj primerov v **manjšem** razredu glede na število prediktorjev, sicer so ocene β pristranske in nestabilne.

**Mera - EPV** (events per variable) = število primerov v manjšem razredu / število prediktorjev. Pogosto pravilo je EPV >= 10.

**Pri nas:** manjši razred je "brez napak" (64 korakov). M4: 64 / 2 = 32, M5: 64 / 4 = 16. Oba sta nad 10. Dummy spremenljivki NNVA in NVA štejeta kot dva prediktorja.

#### 4. Multikolinearnost

**Pomen in mera:** enako kot pri linearni regresiji (glej 2.2, točka 5). VIF je odvisen samo od prediktorjev X, ne od Y ali tipa modela, zato se izračuna na enak način.

**Pri nas:** M4 1,04 (trajanje in čakanje skoraj nista povezana), M5 3,23 (dummy NNVA, isto kot pri M2). Oba pod 5.

#### 5. Vplivne točke

**Pomen in mera:** enako kot pri linearni regresiji (glej 2.2, točka 6) - Cookova razdalja pove, koliko bi se model spremenil brez posameznega koraka. Pri logistični regresiji jo statsmodels izračuna prek [`get_influence`](https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.LogitResults.get_influence.html).

**Pri nas:** nad mejo 4/n je 8 (M4) oziroma 12 (M5) točk, a največja D je 0,135 oziroma 0,073, daleč pod 1. Zato je predpostavka izpolnjena.

#### 6. Neodvisnost opazovanj

**Pomen:** izid enega koraka ni povezan z izidom drugega. Ker so koraki iste iteracije lahko povezani (isti projekt, ista ekipa), je predpostavka po zasnovi vprašljiva, zato je v tabeli označena z "ne".

**Rešitev - cluster-robustne SE** (enako kot v 2.2, točka 4): M5 ocenimo še enkrat z `cluster="iteration"`. Koeficienti ostanejo enaki, spremenijo se SE in p.

**Pri nas:** NNVA se spremeni s p = 0,026 na **p = 0,091** in ni več značilen. Učinek NNVA na napake je torej manj zanesljiv - na zagovoru to pošteno povej. Ostali prediktorji niso bili značilni že prej.

### 2.4 Ordinalni model

Y je `waiting_level` z naravnim vrstnim redom Brez < Zmerno < Visoko.

**Zakaj ne linearna ali multinomska regresija?**
- linearna bi kategorije obravnavala kot števila 0, 1, 2 in predpostavila, da je razmik med njimi enak,
- multinomska bi ignorirala vrstni red in ocenila veliko več parametrov.

**Proportional odds model** (ordinalna logistična regresija): oceni **en** nabor koeficientov β in dva **praga** (θ). Model gleda kumulativne verjetnosti:
- P(Y > Brez) - ali je vsaj nekaj čakanja,
- P(Y > Zmerno) - ali je čakanje visoko.

**Funkcija `fit_ordinal`** uporabi [`OrderedModel`](https://www.statsmodels.org/stable/generated/statsmodels.miscmodels.ordinal_model.OrderedModel.html) z logit povezavo (`distr="logit"`). Formula nima intercepta, ker njegovo vlogo prevzamejo pragovi. Model se oceni z največjim verjetjem, optimizacija pa poteka z algoritmom BFGS (`method="bfgs"`, največ 1000 iteracij). Cluster-robustnih SE za ordinalni model nismo računali.

**Zakaj trajanje ni v modelu?** `waiting_level` je izračunan iz `waiting / (duration + waiting)`, torej trajanje že nastopa v Y (daljši korak pri istem čakanju pomeni manjši delež). Ko smo ga poskusili dodati, je bil koeficient pri enem pragu pozitiven in pri drugem negativen, kar krši predpostavko sorazmernih obetov.

Statistike M6: pseudo-R² = 0,067, LR test p < 0,001 (model je značilen), točnost 0,598. Najpogostejša kategorija predstavlja 55 %, zato je izboljšanje skromno.

#### Predpostavke ordinalne regresije - osnovni pojmi

Tudi tu normalnost in homoskedastičnost napak napovedi ne veljata (Y je kategorija). Ključna predpostavka, ki je specifična za ta model, je **sorazmernost obetov**. Ostale (velikost vzorca, multikolinearnost, neodvisnost) so podobne kot pri logistični regresiji.

**Kako brati p-vrednost:** enako kot pri 2.2 - p >= 0,05 pomeni, da je predpostavka izpolnjena.

#### Povzetek

| Predpostavka | Test / mera | Kaj preverja | M6 |
|---|---|---|---|
| Sorazmerni obeti | test, podoben Brantovemu | enak učinek prediktorja pri obeh pragovih | izpolnjena (min p = 0,18) |
| Velikost vzorca | najmanjša kategorija / prediktor | dovolj primerov (>= 10) | 40 / 4 = 10 |
| Multikolinearnost | VIF | povezanost prediktorjev (< 5) | 2,38 |
| Ordinalnost Y | zasnova | kategorije imajo naraven vrstni red | izpolnjena |
| Neodvisnost opazovanj | zasnova | koraki iste iteracije so lahko povezani | ne |

#### 1. Sorazmerni obeti

**Pomen:** učinek prediktorja je pri obeh pragovih enak (isti β). Npr. napaka poveča obete za "vsaj Zmerno namesto Brez" za enak faktor kot obete za "Visoko namesto največ Zmerno". Samo zato lahko model uporabi **en** β za vsak prediktor.

**Test - podoben Brantovemu** (lastna implementacija v `proportional_odds_test`): ločeno ocenimo dva binarna logita:
1. Y > Brez (0 = Brez, 1 = Zmerno ali Visoko),
2. Y > Zmerno (0 = Brez ali Zmerno, 1 = Visoko).

Za vsak prediktor primerjamo koeficienta iz obeh logitov z z-testom: z = (β₁ - β₂) / √(SE₁² + SE₂²). H0: koeficienta sta enaka. V tabeli predpostavk prikažemo najmanjši p.

**Pri nas:** vse razlike so neznačilne (najmanjši p = 0,18 pri `role_group`), zato je predpostavka izpolnjena. Koeficienti se po predznaku in velikosti nekoliko razlikujejo (npr. NNVA -0,63 in 0,30), a pri tako majhnem vzorcu razlike niso značilne.

#### 2. Velikost vzorca

**Pomen:** dovolj primerov v vsaki kategoriji glede na število prediktorjev - podobno kot EPV pri logistični regresiji.

**Mera:** velikost najmanjše kategorije / število prediktorjev, pravilo >= 10.

**Pri nas:** najmanjša kategorija je Visoko (40 korakov), prediktorjev je 4 (`errors`, NNVA, NVA, Izvedbene), zato 40 / 4 = 10. To je ravno na meji - še en razlog, da modelu nismo dodajali več spremenljivk.

#### 3. Multikolinearnost

**Pomen in mera:** enako kot pri linearni regresiji (glej 2.2, točka 5). Ker je VIF odvisen samo od prediktorjev, ga izračunamo iz pomožne OLS regresije z istimi prediktorji (`waiting ~ errors + C(activity_type) + C(role_group)`) - Y pri tem ni pomemben.

**Pri nas:** največji VIF je 2,38, pod 5.

#### 4. Ordinalnost Y

**Pomen:** kategorije Y imajo naraven vrstni red. To ni statistični test, ampak lastnost zasnove.

**Pri nas:** Brez < Zmerno < Visoko je jasno urejeno (0 %, do 25 %, nad 25 % čakanja), zato je izpolnjena.

#### 5. Neodvisnost opazovanj

**Pomen:** enako kot pri logistični regresiji - koraki iste iteracije so lahko povezani, zato je v tabeli označena z "ne". Za ordinalni model tega nismo dodatno preverili s cluster-robustnimi SE, smer učinkov pa se ujema z M2, kjer so rezultati s cluster-robustnimi SE ostali značilni.

---

## 3 Predstavitev posameznih modelov

### 3.1 Linearna regresija

Vse tri tabele (M1, M2, M3) imajo enake stolpce. Najlažje je, da se naučiš brati eno vrstico, ostale pa bereš enako.

#### Stolpci

| Stolpec | Kaj pove | Kako ga bereš |
|---|---|---|
| **β** | nestandardiziran koeficient: za koliko se spremeni `log_waiting`, ko se X poveča za 1, ob nespremenjenih ostalih X | predznak = smer: + več čakanja, - manj |
| **β (std)** | standardiziran koeficient = β · SD(x) / SD(y); za koliko SD se spremeni Y, ko se X spremeni za 1 SD | za **primerjavo moči** prediktorjev z različnimi enotami; večja absolutna vrednost = močnejši vpliv |
| **SE** | standardna napaka (negotovost ocene β) | manjši SE = natančnejša ocena |
| **t** | β / SE | \|t\| > ~2 pomeni približno značilno |
| **p** | test H0: β = 0 | p < 0,05 = prediktor je značilen |
| **95 % IZ** | interval zaupanja, v katerem je pravi β s 95 % zaupanjem | če **ne vsebuje 0**, je značilen |
| **Učinek (%)** | 100 · (e^β - 1); ker je Y logaritmiran, je učinek relativen (v %) | to uporabiš za razlago z besedami |
| **Značilen** | da/ne (p < 0,05) | |
| **Interpretacija** | naš opis z besedami | |

#### Vrstni red branja ene vrstice

1. **Ali je značilen?** Pogledaš p ali stolpec "Značilen". Če ni, rečeš samo "ni značilnega vpliva" in naprej ne interpretiraš.
2. **Smer** - predznak β.
3. **Velikost** - stolpec Učinek (%).
4. **Primerjava z ostalimi** - β (std).

#### Kako se bere učinek pri log-Y

Y = log(čakanje + 1). Če se X poveča za 1, se (čakanje + 1) pomnoži z e^β. Kako to bereš, je odvisno od vrste prediktorja:

| Vrsta X | Pomen β | Primer iz M2 |
|---|---|---|
| **števna** (`errors`) | +1 enota X - čakanje se pomnoži z e^β | β = 0,149, e^0,149 = 1,16 - **vsaka napaka več pomeni ~16 % več čakanja** |
| **dummy** (NVA) | razlika glede na referenčno kategorijo (VA) | β = 0,717, e^0,717 = 2,05 - **NVA koraki imajo ~2-krat (+105 %) več čakanja kot VA**, pri enakem trajanju in številu napak |
| **logaritmirana** (`log_duration`) | +1 v logu = (trajanje + 1) se pomnoži z e ≈ 2,7 | β = 0,382, e^0,382 = 1,47 - **2,7-krat daljši korak ima ~47 % več čakanja** |

Pri `log_duration` (log-log) je β v bistvu **elastičnost**: 1 % daljši korak pomeni ~0,38 % več čakanja. Natančneje velja vse za "čakanje + 1 h", za razlago pa je dovolj reči "čakanje".

**Intercept** v vseh tabelah ne interpretiramo - je napoved za VA korak s trajanjem 0 in brez napak, kar v praksi ne obstaja (glej razlago intercepta v poglavju 2).

#### M1: `log_waiting ~ log_duration`

| | β | β (std) | p | Učinek |
|---|---|---|---|---|
| log_duration | 0,234 | 0,199 | 0,006 | +26 % |

Daljši koraki imajo značilno več čakanja: 2,7-krat daljši korak ima ~26 % več čakanja. Samo trajanje pa pojasni le 4 % variabilnosti (R² = 0,04).

#### M2 (izbrani model)

| | β | β (std) | p | Učinek | Značilen |
|---|---|---|---|---|---|
| NNVA | 0,537 | 0,232 | 0,063 | +71 % | ne |
| NVA | 0,717 | **0,327** | 0,005 | +105 % | da |
| log_duration | 0,382 | **0,325** | 0,001 | +47 % | da |
| errors | 0,149 | 0,170 | 0,026 | +16 % | da |

- **NVA:** NVA koraki (pregled kode, QA, odprava napak, končno testiranje) imajo ~2-krat več čakanja kot VA pri enakem trajanju in številu napak.
- **Trajanje:** 2,7-krat daljši korak ima ~47 % več čakanja.
- **Napake:** vsaka dodatna napaka pomeni ~16 % več čakanja.
- **NNVA:** učinek bi bil +71 %, a **ni značilen** (p = 0,063, IZ vsebuje 0), zato ga ne interpretiramo kot dejanski učinek. Opomba: s cluster-robustnimi SE je značilen (p = 0,001), zato je pri njem dobro biti previden v obe smeri.
- **Primerjava (β std):** NVA (0,33) in trajanje (0,33) imata približno enako močan vpliv, napake (0,17) približno pol manjšega.

**Zanimivost:** β za trajanje se iz M1 (0,23) v M2 poveča na 0,38. Ko kontroliramo tip aktivnosti, se učinek trajanja bolj pokaže - VA koraki (razvoj) so dolgi, a imajo malo čakanja, kar je v M1 "zakrilo" povezavo.

#### M3: dodani faza, skupina vlog, interakcija

| | β | p | Učinek | Značilen |
|---|---|---|---|---|
| Izvedbene vloge | -0,472 | 0,038 | -38 % | da |
| log_duration | 0,362 | 0,027 | +44 % | da |
| errors | 0,084 | 0,582 | +9 % | ne |
| log_duration:errors | 0,035 | 0,626 | +4 % | ne |
| NVA, NNVA, faze | | > 0,1 | | ne |

- **Izvedbene vloge** imajo ~38 % manj čakanja kot poslovne (vodja, stranka). Na korakih, ki jih izvajata vodja ali stranka, se čaka več - verjetno na odziv stranke.
- **Napake niso več značilne**, ker se njihov učinek razdeli med glavni učinek in interakcijo. Ta sta močno povezana (VIF 6-8), zato so SE velike (SE za `errors`: 0,066 v M2, 0,153 v M3).
- **Tudi NVA ni več značilen**, ker se njegov učinek delno prekriva s fazo (NVA koraki so večinoma v zaključni fazi).
- **Interakcija ni značilna** - vpliv napak na čakanje ni odvisen od dolžine koraka.

Zato M3 ni boljši: dodane spremenljivke "razredčijo" učinke, prinesejo pa malo novega (slabši AIC, BIC in CV).

**Za zagovor (M2):** "NVA koraki imajo približno dvakrat več čakanja kot VA, 2,7-krat daljši korak ima 47 % več čakanja, vsaka napaka pa doda okoli 16 %. Po standardiziranih koeficientih imata tip NVA in trajanje enako močan vpliv, napake pa pol manjšega. NNVA ni značilen."

### 3.2 Logistična regresija

Tabeli M4 in M5 imata enake stolpce. Princip branja je enak kot pri linearni regresiji, le da namesto učinka v % beremo **razmerje obetov (OR)**.

#### Obeti in razmerje obetov

**Obeti** (angl. odds) so drug način zapisa verjetnosti: obeti = p / (1 - p), torej verjetnost, da se dogodek zgodi, deljeno z verjetnostjo, da se ne zgodi. Povedo, kolikokrat je dogodek bolj verjeten kot njegovo nasprotje (kot pri stavah "4 proti 1").

| Verjetnost napake p | Obeti | Kako se bere |
|---|---|---|
| 0,50 | 1 | 1 proti 1 - napaka in brez napake sta enako verjetni |
| 0,80 | 4 | 4 proti 1 v korist napake |
| 0,20 | 0,25 | 1 proti 4 - napaka je 4-krat manj verjetna kot brez napake |

Pri nas ima 125 od 189 korakov napako, zato so obeti 125 / 64 ≈ 1,95.

**Razmerje obetov** (OR, odds ratio) = e^β. Ker logistična regresija modelira logaritem obetov, je β na logaritemski lestvici; z e^β ga pretvorimo nazaj. OR pove, **kolikokrat se obeti pomnožijo**, ko se prediktor poveča za 1 (oziroma ko kategorijo primerjamo z referenčno): OR = 1 ni učinka, OR > 1 večji obeti (1,3 = +30 %), OR < 1 manjši obeti (0,25 = 4-krat manjši). Če IZ za OR vsebuje 1, učinek ni značilen.

**Obeti ≠ verjetnost:** OR 0,25 pomeni, da so **obeti** 4-krat manjši, ne pa, da je verjetnost 4-krat manjša. Za koliko se spremeni verjetnost, je odvisno od izhodiščne verjetnosti (kje na S-krivulji smo). Pri majhnih verjetnostih (npr. 0,05) sta OR in razmerje verjetnosti skoraj enaka, pri velikih (kot 0,72 pri nas) se močno razlikujeta. Zato v interpretaciji pišemo "4-krat manjše obete".

#### Stolpci

| Stolpec | Kaj pove | Kako ga bereš |
|---|---|---|
| **β** | sprememba logita (log-obetov), ko se X poveča za 1 | samo predznak: + večji obeti za napako, - manjši |
| **OR (e^β)** | razmerje obetov: kolikokrat se obeti za napako pomnožijo | **glavni stolpec za razlago** |
| **SE** | negotovost ocene β | |
| **Wald** | (β / SE)², porazdelitev χ² z 1 df | Wald > 3,84 pomeni značilno (p < 0,05) |
| **p** | Waldov test H0: β = 0 oziroma OR = 1 | p < 0,05 = značilen |
| **OR 95 % IZ** | interval zaupanja za OR | če **vsebuje 1**, ni značilen |
| **Značilen / Interpretacija** | da/ne in naš opis | |

β in OR povesta isto, le na drugi lestvici: β = 0 ↔ OR = 1, β > 0 ↔ OR > 1, β < 0 ↔ OR < 1. Stolpca β (std) ni - moči prediktorjev pri logistični regresiji primerjamo prek OR in p.

#### Vrstni red branja ene vrstice

1. **Ali je značilen?** Pogledaš p oziroma ali IZ za OR vsebuje 1.
2. **Smer:** OR večji ali manjši od 1.
3. **Velikost:** OR preračunaš v besede:
   - OR > 1: (OR - 1) · 100 % večji obeti (npr. 1,42 = +42 %),
   - OR < 1: 1 / OR-krat manjši obeti (npr. 0,25 = 4-krat manjši) ali (1 - OR) · 100 % manjši (-75 %).
4. Vedno govoriš o **obetih**, ne o verjetnosti.

#### Kako se bere OR glede na vrsto prediktorja

| Vrsta X | Pomen OR | Primer |
|---|---|---|
| **dummy** (NNVA) | obeti v kategoriji glede na referenčno (VA) | OR = 0,25 - NNVA koraki imajo 4-krat manjše obete za napako kot VA |
| **logaritmirana** (`log_duration`, `log_waiting`) | +1 v logu = 2,7-krat daljši korak | OR = 1,42 - 2,7-krat daljši korak ima 42 % večje obete za napako |
| **intercept** | obeti za VA korak s trajanjem 0 in čakanjem 0 | ne interpretiramo kot učinek, je samo izhodišče |

#### M4: `has_errors_bin ~ log_duration + log_waiting`

| | β | OR | p | OR 95 % IZ | Značilen |
|---|---|---|---|---|---|
| log_duration | 0,350 | 1,42 | 0,060 | 0,99-2,04 | ne |
| log_waiting | 0,112 | 1,12 | 0,454 | 0,83-1,50 | ne |

- **Trajanje:** 2,7-krat daljši korak bi imel 42 % večje obete za napako, a učinek **ni značilen** (p = 0,06, IZ ravno vsebuje 1) - je na meji in nakazuje trend.
- **Čakanje:** ni povezano s pojavom napak (p = 0,45).
- Tudi **model kot celota ni značilen** (LR test p = 0,079) - čas sam ne napove napak.

#### M5: + tip aktivnosti

| | β | OR | p | OR 95 % IZ | Značilen |
|---|---|---|---|---|---|
| NNVA | -1,400 | **0,25** | 0,026 | 0,07-0,85 | **da** |
| NVA | 0,291 | 1,34 | 0,622 | 0,42-4,24 | ne |
| log_duration | 0,065 | 1,07 | 0,810 | 0,63-1,81 | ne |
| log_waiting | 0,025 | 1,03 | 0,875 | 0,75-1,41 | ne |

- **NNVA:** OR = 0,25 - NNVA koraki (zbiranje zahtev, nalaganje na testno okolje) imajo **4-krat manjše obete za napako** kot VA koraki pri enakem trajanju in čakanju. To je **edini značilen učinek** in se ujema z navzkrižno tabelo (pri zbiranju zahtev ima napako le 1 od 21 korakov) - na teh korakih se napake redko odkrijejo.
- **NVA:** ni značilno drugačen od VA. Interval 0,42-4,24 je zelo širok, učinek je zelo negotov.
- **Trajanje:** v M4 je bil OR 1,42, v M5 samo še 1,07. Ko dodamo tip aktivnosti, trajanje izgubi vpliv - v M4 je bilo delno le "nadomestek" za tip aktivnosti (NNVA koraki so kratki in imajo malo napak).
- **Čakanje:** ni povezano z napakami.

**Pozor (cluster-robustne SE):** s cluster-robustnimi SE NNVA **ni več značilen** (p = 0,091), zato je učinek manj zanesljiv - to je pošteno povedati.

**Primer preračuna v verjetnost** (korak s trajanjem 0 in čakanjem 0):

| | Obeti | Verjetnost napake |
|---|---|---|
| VA korak | e^0,953 = 2,60 (intercept) | 2,60 / 3,60 = 0,72 |
| NNVA korak | 2,60 × 0,25 = 0,64 | 0,64 / 1,64 = 0,39 |

Obeti so 4-krat manjši, verjetnost pa se zmanjša z 72 % na 39 % (ne na 18 %).

#### Razlika glede na linearno regresijo

| | Linearna (3.1) | Logistična (3.2) |
|---|---|---|
| Y | koliko čakanja | ali je napaka (0/1) |
| Koeficient za razlago | Učinek (%) = e^β - 1 | OR = e^β |
| Pomen | sprememba **čakanja** v % | sprememba **obetov** za napako |
| Test | t-test | Waldov test (χ²) |
| Ni učinka pri | β = 0, IZ vsebuje 0 | OR = 1, IZ vsebuje 1 |

**Za zagovor (M5):** "Edini značilen prediktor je tip NNVA z OR 0,25, zato imajo NNVA koraki štirikrat manjše obete za napako kot VA koraki. To ni isto kot štirikrat manjša verjetnost. Trajanje in čakanje nista povezana z napakami; ko upoštevamo tip aktivnosti, trajanje izgubi vpliv. S cluster-robustnimi SE tudi NNVA ni več značilen, zato je ta učinek manj zanesljiv."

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

**Zakaj lahko uporabimo linearno regresijo, če normalnost ni izpolnjena?** Za nepristranske koeficiente (Gauss-Markov) normalnost ni potrebna, potrebne so linearnost, homoskedastičnost in neodvisnost, ki so izpolnjene. Normalnost vpliva le na točnost p-vrednosti, ki pa so pri n = 189 zaradi CLT približno pravilne. Zaradi 55 % ničel linearni model ni idealen, zato ga dopolnjujeta logistični in ordinalni model.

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

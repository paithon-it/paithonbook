---
titolo_ricerca: "Metodi auto-supervisionati: le quattro famiglie"
descrizione: "Le quattro famiglie dell'apprendimento auto-supervisionato
  (respingere, differenziare le reti, vincolare le statistiche, ricostruire) a
  confronto."
---
# Quattro modi di fabbricare il segnale

I metodi auto-supervisionati sono decine, e i loro nomi sembrano tutti diversi.
Se però si guarda che cosa fanno, e non come si chiamano, si scopre che
rispondono tutti alla stessa domanda, e che la domanda nasce da una sola
difficoltà.

Il pretesto, come l'ha definito l’{doc}`apertura del capitolo
</AutoSupervisione/overview>`, è un compito la cui risposta sta già nei dati.
Un compito costruito in questo modo ha però un difetto intrinseco: quasi sempre
ammette una soluzione banale, che lo risolve senza che il modello abbia capito
niente. Consideriamo ad esempio due **viste** della stessa foto, cioè due
versioni trasformate della stessa immagine (due ritagli diversi, oppure la
stessa scena con i colori alterati), e chiediamo che le loro rappresentazioni
coincidano. La soluzione banale consiste nel dare a tutte le foto la stessa
rappresentazione: l'accordo fra le viste è perfetto e la perdita è nulla, ma il
modello non ha guardato niente. Questa soluzione costante è una risposta vuota,
e si chiama **collasso** (*collapse*). La stessa soluzione compare
nei {doc}`modelli a energia
</ModelliEnergia/energia-come-compatibilita>`, sotto forma di un'energia bassa
dappertutto, che giudica compatibile ogni coppia.

[La domanda da porsi, dunque, non riguarda il pretesto ma ciò che impedisce la
risposta vuota]{.pt-matita}. Le quattro famiglie di metodi sono quattro modi di
rispondere a questa domanda, e quattro risposte si ricordano più facilmente
delle decine di sigle dei singoli metodi.

## La prima: respingere

Al modello si dà una delle due viste. L'altra, la vista gemella, viene nascosta
in mezzo a molte viste prese da foto diverse, e il compito è ritrovarla. Nel
linguaggio tecnico la vista gemella si chiama **positivo**, mentre le altre si
chiamano **negativi**, perché formano con la vista di partenza le coppie
sbagliate da respingere. La rappresentazione della vista di partenza deve
avvicinarsi a quella del positivo e allontanarsi da quelle dei negativi, e
questo esclude la risposta vuota per costruzione. Se infatti tutte le foto
hanno la stessa rappresentazione, il positivo non si distingue da nessun
negativo, e la perdita sale al valore che avrebbe scegliendo a caso fra i $K$
candidati, cioè $\log K$.

Si tratta della famiglia **contrastiva**, descritta per intero in
{doc}`Imparare a vedere senza etichette </VisioneArtificiale/senza-etichette>`:
lì si trovano lo schema di base, il costo dei negativi e la coda di negativi già
elaborati, che permette di averne molti senza doverli calcolare tutti insieme.
Qui interessa solo il posto che la famiglia occupa fra le quattro: [a
impedire il collasso è una forza che allontana]{.pt-matita}.

Il limite di questa famiglia sta proprio nei negativi: perché la perdita
funzioni bene ne servono migliaia, e la rete deve elaborarli tutti. Per evitare
questo costo la seconda e la terza famiglia hanno cercato un'altra strada. La
quarta, quella che ricostruisce il pezzo coperto, ha invece un'origine
indipendente: applicata al testo, esisteva già dal 2018 con BERT, prima delle
altre due.

## La seconda: rendere le due reti diverse

La seconda famiglia elimina i negativi, e al loro posto mette due reti con
ruoli diversi, che la letteratura chiama studente e insegnante. Le due reti
guardano due viste della stessa foto, e lo studente deve prevedere che cosa
produce l'insegnante. Nessuna forza allontana più le rappresentazioni l'una
dall'altra: [a impedire il collasso è il fatto che le due reti non sono
intercambiabili]{.pt-matita}. Solo lo studente si corregge: la correzione,
cioè il gradiente della perdita, scorre soltanto nella rete dello studente, uno
dei due rami del modello, mentre l'insegnante resta fermo per quel passo.
Questa interruzione del gradiente si chiama *stop-gradient*.

Il modo di rompere la simmetria fra le due reti cambia da un metodo all'altro.
In BYOL l'insegnante è una copia lenta dello studente: i suoi pesi sono una
media mobile di quelli dello studente, e li seguono con ritardo; solo lo
studente, poi, ha una testa di predizione, cioè un passaggio in più prima del
confronto. In SimSiam le due reti hanno gli stessi pesi, e servono insieme la
testa di predizione su un ramo e lo stop-gradient sull'altro: senza l'una o
senza l'altro, il modello collassa. In DINO le architetture sono identiche, e
servono la copia lenta e due modifiche all'uscita dell'insegnante. La prima è
la centratura (*centering*), che sottrae la risposta media e impedisce
all'insegnante di dire sempre la stessa cosa; la seconda è l'affilatura
(*sharpening*), che rende la risposta più netta e gli impedisce di dire un po’
di tutto.

Questa è la famiglia della **distillazione**, così chiamata perché una rete
impara dall'uscita dell'altra. Anche di questa famiglia si occupa
{doc}`Imparare a vedere senza etichette </VisioneArtificiale/senza-etichette>`,
con le formule di BYOL e la scena dell'allievo e dell'insegnante. Fra le
quattro famiglie, la distillazione è quella che impedisce il collasso con
un'asimmetria, cioè con una differenza nella costruzione dei due rami.

Questa famiglia, però, ha anche una particolarità che le altre tre non hanno:
la sua perdita non vieta il collasso. In BYOL e in SimSiam la perdita è la
distanza fra la predizione dello studente e l'uscita dell'insegnante, entrambe
normalizzate, e sulla soluzione costante vale zero, cioè il suo valore minimo.
Per la perdita, il collasso è una soluzione
perfetta, e a tenerlo lontano non è la funzione da minimizzare ma il percorso
che l'addestramento segue per minimizzarla. Per lo stesso motivo è anche la
famiglia di cui si capisce meno *perché* funzioni: i risultati sono arrivati
prima, e la spiegazione dopo, un pezzo alla volta e su modelli semplificati
{cite}`tian2021understanding`. La terza famiglia segue la strada opposta, e
scrive in modo esplicito, dentro la perdita, il termine che impedisce il
collasso.

## La terza: vincolare le statistiche

La terza famiglia si descrive meglio con un minimo di notazione. La
rappresentazione che il modello produce per ogni foto è un vettore
$\mathbf{z}$ di $D$ numeri, le sue coordinate. Questa famiglia non allontana
gli esempi gli uni dagli altri e non si affida a un'asimmetria fra i rami. La
sua perdita considera le statistiche di ciascuna coordinata e di ogni coppia di
coordinate, calcolate su un batch di esempi, e impone su di esse una condizione
che la risposta vuota non può soddisfare. È la famiglia della **riduzione di
ridondanza** (*redundancy reduction*), che LeCun chiama famiglia dei
metodi *regolarizzati*.

L'idea non è nata nell'informatica: in un saggio raccolto nel volume *Sensory
Communication* del 1961 {cite}`barlow1961possible`, il neurofisiologo Horace
Barlow propose che il compito dei primi stadi del sistema sensoriale fosse
ridurre la ridondanza. Ridurla vuol dire ricodificare il segnale in modo che
ciascuna delle sue componenti dica una cosa propria, invece di ripetere le
altre. Sessant'anni dopo un metodo di apprendimento, Barlow Twins, ha preso il
nome da lui proprio per questa ragione, come dichiarano gli stessi autori
{cite}`zbontar2021barlow`.

`````{tab} Elementare

Ogni fotografia va descritta compilando una scheda di otto caselle, in ciascuna
delle quali si scrive un numero. Non siamo noi a decidere il significato delle
caselle: è il modello a scoprire che cosa scriverci.

Perché la scheda sia buona devono valere due regole, la somiglianza e la
varietà, che chiedono cose diverse.

La prima regola è la somiglianza: se compili la scheda guardando due ritagli
diversi della stessa foto, le due schede devono essere uguali. L'uguaglianza,
però, va intesa in un senso preciso, perché una casella che scrive sempre lo
stesso numero è uguale su tutte le foto e non dice niente. Per questo, prima di
confrontare le due schede, si guarda che cosa ogni casella ha scritto su un
mucchio di altre foto, esaminate insieme a quella. Se la casella 4 scrive 7 per
un gatto, 7 per una barca e 7 per una montagna, il fatto che scriva 7 anche sui
due ritagli non prova niente. Per la regola della somiglianza conta solo una
casella che cambia da una foto all'altra, e che cambia allo stesso modo sui due
ritagli. Così, per questa regola, due schede identiche soltanto perché tutte
le caselle sono bloccate non si somigliano affatto.

La seconda regola è la varietà: le otto caselle devono dire otto cose diverse.
Se la casella 3 dice sempre la stessa cosa della casella 5, la tua scheda ha
otto caselle ma ne vale sette, e una casella è sprecata. Siamo noi a decidere
quanto debba contare la varietà rispetto alla somiglianza, con un numero che dà
più peso all'una o all'altra.

Con queste regole la famiglia non ha bisogno né di esempi da respingere né di
due reti rese diverse apposta: [le due regole fermano due modi diversi di
sbagliare, e insieme li escludono entrambi]{.pt-matita}. La somiglianza ferma
la risposta vuota, cioè la scheda che descrive tutte le foto allo stesso modo:
le caselle bloccate non contano come somiglianti, non c'è niente da premiare e
la regola resta insoddisfatta per intero. La varietà ferma invece un errore più
sottile, la scheda che cambia da foto a foto ma dice otto volte la stessa cosa:
in questo caso i due ritagli si somigliano quanto devono, e a essere punito è
lo spreco delle caselle. In tutti e due i casi la penalità è scritta nel
punteggio con cui si giudica la scheda, e non dipende dal percorso con cui il
modello impara a compilarla.

Un secondo metodo, VICReg, formula le stesse richieste in un altro modo. La
somiglianza chiede soltanto che le due schede siano vicine, senza il controllo
sulle altre foto. La casella bloccata, invece di non contare, riceve una multa:
ogni casella deve variare almeno di una certa quantità da una foto all'altra, e
se varia meno scatta la multa. La varietà resta, e punisce due caselle che
dicono la stessa cosa. Sia la multa sia la varietà valutano ogni scheda
separatamente, senza confrontarla con l'altra. Questo ha una conseguenza
pratica: due persone diverse possono compilare le due schede, ciascuna con il
proprio metodo e perfino guardando materiali diversi, perché le schede devono
somigliarsi nel risultato e non nel modo in cui sono scritte.

`````

`````{tab} Superiore

Siano $\mathbf{Z}^A, \mathbf{Z}^B \in \mathbb{R}^{N \times D}$ le
rappresentazioni di un batch di $N$ esempi nelle due viste, con $D$ coordinate,
ciascuna standardizzata sul batch (media nulla e varianza unitaria). Definiamo
la **matrice di cross-correlazione**

$$
\mathbf{C} = \frac{1}{N} \, (\mathbf{Z}^A)^\top \mathbf{Z}^B
\in \mathbb{R}^{D \times D},
\qquad
C_{ij} = \frac{1}{N} \sum_{n=1}^{N} Z^A_{ni} \, Z^B_{nj},
$$

dove $C_{ij}$ è la correlazione fra la coordinata $i$ della prima vista e la
coordinata $j$ della seconda. Il metodo **Barlow Twins**
{cite}`zbontar2021barlow` richiede che $\mathbf{C}$ sia la più vicina possibile
alla matrice identità, e a questo scopo minimizza la perdita

$$
\mathcal{L} = \underbrace{\sum_{i=1}^{D} (1 - C_{ii})^2}_{\text{invarianza}}
\; + \; \lambda \underbrace{\sum_{i=1}^{D} \sum_{j \neq i} C_{ij}^2}_{\text{riduzione di ridondanza}},
$$

dove il coefficiente $\lambda > 0$ stabilisce il peso del secondo termine
rispetto al primo. L'interpretazione è immediata: portare la diagonale a uno
impone che ogni coordinata sia invariante rispetto alla vista, mentre portare a
zero gli elementi fuori diagonale impone che coordinate diverse siano
scorrelate, cioè che non si ripetano. Nel lavoro
originale $\lambda = 5 \cdot 10^{-3}$, il proiettore produce $D = 8192$
coordinate e il batch contiene $N = 2048$ esempi. Gli autori osservano che la
prestazione resta quasi invariata fino a batch di $256$ esempi, una dimensione
alla quale SimCLR perde circa quattro punti. Con $N < D$, tuttavia, l'identità
non è raggiungibile: poiché le colonne di $\mathbf{Z}^A$ sono centrate sul
batch, $\mathbf{C}$ ha rango al più $N - 1$, e la perdita agisce come una
penalità da rendere piccola, non come un vincolo da soddisfare.

Il meccanismo che impedisce il collasso non è una proprietà emergente: ciascuno
dei due termini esclude un collasso diverso. Se l'uscita è costante, nella
standardizzazione si annullano sia il numeratore sia la deviazione standard, e
con la costante $\varepsilon$ che ogni implementazione aggiunge al denominatore
tutti gli elementi di $\mathbf{C}$ diventano nulli. In questo caso la perdita è
dovuta interamente al termine di invarianza, che vale $D$, mentre il termine di
ridondanza vale zero. Se invece l'uscita varia ma tutte le coordinate portano
lo stesso segnale, che è la forma più insidiosa del collasso, dopo la
standardizzazione le colonne di $\mathbf{Z}^A$ sono identiche fra loro, e lo
stesso vale per quelle di $\mathbf{Z}^B$. Ogni elemento di $\mathbf{C}$ assume
allora lo stesso valore $\rho$ della diagonale, e il termine di ridondanza vale
$\lambda \, D(D-1) \, \rho^2$: tutti i $D(D-1)$ elementi fuori diagonale sono
grandi quanto quelli della diagonale. Una rappresentazione con la stessa
diagonale e coordinate scorrelate darebbe invece, su un batch di $N$ esempi,
elementi fuori diagonale dell'ordine di $1/\sqrt{N}$, e quindi un termine di
ridondanza circa $N\rho^2$ volte più piccolo: con i $2048$ esempi del lavoro
originale e $\rho$ vicino a uno, circa duemila volte. Non serve dunque un
argomento sulla dinamica dell'ottimizzazione: [la penalità si legge
direttamente sul valore della perdita, perché è scritta
nell'obiettivo]{.pt-matita}.

**VICReg** {cite}`bardes2022vicreg` raggiunge lo stesso scopo con tre termini
espliciti. Siano $\mathbf{z}_n$ le righe di $\mathbf{Z}$,
$\boldsymbol{\Sigma}(\mathbf{Z}) = \frac{1}{N-1}\sum_n (\mathbf{z}_n -
\bar{\mathbf{z}})(\mathbf{z}_n - \bar{\mathbf{z}})^\top$
la covarianza *di un solo ramo* e $\mathbf{z}^{j}$ la colonna $j$. La perdita è

$$
\mathcal{L} = \lambda_{\text{inv}} \frac{1}{N}\sum_{n}
\big\lVert \mathbf{z}^A_n - \mathbf{z}^B_n \big\rVert^2
+ \lambda_{\text{var}} \big[v(\mathbf{Z}^A) + v(\mathbf{Z}^B)\big]
+ \lambda_{\text{cov}} \big[c(\mathbf{Z}^A) + c(\mathbf{Z}^B)\big],
$$

$$
v(\mathbf{Z}) = \frac{1}{D}\sum_{j=1}^{D}
\max\!\Big(0,\; \gamma - \sqrt{\operatorname{Var}(\mathbf{z}^{j}) + \varepsilon}\Big),
\qquad
c(\mathbf{Z}) = \frac{1}{D}\sum_{i \neq j} \Sigma_{ij}(\mathbf{Z})^2,
$$

con soglia $\gamma = 1$ e pesi $25$, $25$, $1$ nel lavoro originale. Rispetto a
Barlow Twins cambiano due aspetti. Il termine di varianza è una *hinge*, che
penalizza una coordinata soltanto quando la sua deviazione standard scende sotto
la soglia; la decorrelazione, inoltre, si impone all'interno di ciascun ramo,
senza standardizzare e senza incrociare i rami. Gli autori presentano queste
scelte come una critica alla seconda famiglia: il collasso, scrivono, «è spesso
evitato attraverso bias impliciti nell'architettura di apprendimento, che spesso
mancano di una giustificazione o di un'interpretazione chiara», mentre VICReg
«evita esplicitamente il problema del collasso» con un termine di
regolarizzazione sulla varianza. Ne seguono due conseguenze concrete: le due
reti non devono condividere i pesi né essere l'una la copia lenta dell'altra, e
i due rami possono avere architetture diverse o perfino ingressi di natura
diversa.

**SwAV** {cite}`caron2020swav` si colloca a metà fra questa famiglia e la
prima. Non confronta le rappresentazioni a coppie: assegna ogni vista a un
insieme di prototipi, e predice l'assegnazione di una vista a partire dalla
rappresentazione dell'altra. A impedire il collasso è un vincolo di
equipartizione fra i prototipi. Con $J$ prototipi, raccolti nelle colonne di
$\mathbf{M} \in \mathbb{R}^{D \times J}$, e con le rappresentazioni del batch
nelle righe di $\mathbf{Z}$, le assegnazioni
$\mathbf{Q} \in \mathbb{R}_{+}^{J \times N}$ si cercano nell'insieme

$$
\Big\{\, \mathbf{Q} \;:\; \mathbf{Q}\,\mathbf{1}_N = \tfrac{1}{J}\,\mathbf{1}_J,
\;\; \mathbf{Q}^\top \mathbf{1}_J = \tfrac{1}{N}\,\mathbf{1}_N \,\Big\},
$$

che assegna a ogni prototipo la stessa quota del batch: mandare tutte le viste
sullo stesso prototipo, che sarebbe la risposta vuota, è escluso per
costruzione. La soluzione ha la forma $\mathbf{Q}^* =
\operatorname{Diag}(\mathbf{u})\, \exp\!\big(\mathbf{M}^\top \mathbf{Z}^\top /
\eta\big)\, \operatorname{Diag}(\mathbf{v})$, dove $\eta$ regola quanto le
assegnazioni restano sfumate (gli autori lo chiamano $\varepsilon$ e lo fissano
a $0{,}05$), e i vettori $\mathbf{u}$ e $\mathbf{v}$ si calcolano con
l'algoritmo di Sinkhorn-Knopp, per il quale bastano tre iterazioni. Mathilde
Caron è prima autrice anche di DINO, il metodo di distillazione della seconda
famiglia {cite}`caron2021emerging`. Nei due metodi l'equipartizione e la
centratura svolgono la stessa funzione: impedire che una componente dell'uscita
assorba tutta la massa. In DINO la sola centratura spinge verso l'uniformità, e
a spingere nel verso opposto serve l'affilatura; in SwAV l'equipartizione
esclude il prototipo unico ma non l'assegnazione uniforme di ogni vista, e nel
verso opposto spinge il valore piccolo di $\eta$.

`````

Un programma di una cinquantina di righe, senza dataset e senza addestrare
modelli di grandi dimensioni, mostra che chiedere a otto coordinate di dire otto
cose diverse è un'operazione concreta, e non una metafora. Partiamo di
proposito dal caso interessante, cioè da un modello ridondante: otto coordinate
che all'inizio dicono quasi tutte la stessa cosa, e che lasciano al vincolo
qualcosa da correggere.

Il programma confronta ogni coordinata della prima vista con ogni coordinata
della seconda, e ne ricava una tabella quadrata di correlazioni, la matrice
$\mathbf{C}$ di Barlow Twins. Sulla **diagonale** ogni coordinata della prima
vista è confrontata con la stessa coordinata della seconda, e lì si legge se le
due viste hanno ricevuto la stessa descrizione; **fuori diagonale** ogni
coordinata è confrontata con le altre, e lì si legge quanto le coordinate si
ripetono. Le due viste hanno lo stesso
contenuto ma un disturbo diverso, che il codice chiama rumore, e per questo la
loro somiglianza non può raggiungere il massimo: ha un tetto, che il programma
calcola e stampa prima di cominciare.

```python
import torch

torch.manual_seed(0)
N, D_IN, D = 512, 32, 8      # esempi, dimensioni in ingresso, coordinate finali

# Due VISTE dello stesso esempio: stesso contenuto, disturbi indipendenti.
contenuto = torch.randn(N, D_IN)
RUMORE_VISTA = 0.3
vista_a = contenuto + RUMORE_VISTA * torch.randn(N, D_IN)
vista_b = contenuto + RUMORE_VISTA * torch.randn(N, D_IN)

# Partenza RIDONDANTE, ed e' il caso interessante: le otto coordinate nascono
# quasi uguali fra loro, cioe' il modello dice otto volte la stessa cosa.
proiettore = torch.nn.Linear(D_IN, D, bias=False)
with torch.no_grad():
    proiettore.weight.copy_(proiettore.weight[0] + 0.05 * torch.randn(D, D_IN))

def correlazione(za, zb):
    """Cross-correlazione fra le due viste, ogni coordinata standardizzata."""
    za = (za - za.mean(0)) / (za.std(0) + 1e-9)
    zb = (zb - zb.mean(0)) / (zb.std(0) + 1e-9)
    return (za.T @ zb) / za.shape[0]

def barlow(c, lam=0.05):
    """Diagonale verso 1 (invarianza), fuori diagonale verso 0 (ridondanza)."""
    diag = torch.diagonal(c)
    fuori = c - torch.diag_embed(diag)
    return ((diag - 1) ** 2).sum() + lam * (fuori ** 2).sum()

def referto(eti, va=None, vb=None):
    va, vb = (vista_a if va is None else va), (vista_b if vb is None else vb)
    with torch.no_grad():
        c = correlazione(proiettore(va), proiettore(vb))
        d, f = torch.diagonal(c), c - torch.diag_embed(torch.diagonal(c))
        print(f"{eti:14s} diagonale {d.mean():5.2f}   "
              f"fuori diagonale {f.abs().sum() / (D * D - D):5.2f}")

# La diagonale non potra' arrivare a 1: le due viste hanno rumore indipendente,
# quindi la loro correlazione ha un tetto, ed e' questo.
print(f"tetto della diagonale, imposto dal rumore: "
      f"{1 / (1 + RUMORE_VISTA ** 2):.2f}\n")

referto("all'inizio")
ott = torch.optim.SGD(proiettore.parameters(), lr=0.05)
for passo in range(1, 601):
    ott.zero_grad()
    barlow(correlazione(proiettore(vista_a), proiettore(vista_b))).backward()
    ott.step()
    if passo in (100, 600):
        referto(f"dopo {passo}")

# Lo stesso proiettore su esempi MAI VISTI. Serve a separare due cose che sulla
# diagonale si confondono: il tetto imposto dal rumore delle viste, e il fatto
# che un proiettore lineare si adatti anche alle 512 righe che ha davanti.
nuovo = torch.randn(4 * N, D_IN)
referto("su dati nuovi",
        nuovo + RUMORE_VISTA * torch.randn(4 * N, D_IN),
        nuovo + RUMORE_VISTA * torch.randn(4 * N, D_IN))
```

```text
tetto della diagonale, imposto dal rumore: 0.92

all'inizio     diagonale  0.92   fuori diagonale  0.70
dopo 100       diagonale  0.92   fuori diagonale  0.01
dopo 600       diagonale  0.93   fuori diagonale  0.01
su dati nuovi  diagonale  0.92   fuori diagonale  0.03
```

Le due colonne stampate si comportano in modo molto diverso. Il valore fuori
diagonale crolla da $0{,}70$ a $0{,}01$: le otto coordinate smettono di
ripetersi e cominciano a dire otto cose distinte. La diagonale, invece, parte
già dal tetto imposto dal rumore, $0{,}92$, e vi rimane.

Dopo seicento passi la diagonale segna $0{,}93$, un centesimo sopra quel tetto.
Il centesimo in più viene dall'adattamento al campione: il proiettore, cioè lo
strato lineare che produce le otto coordinate, è stato regolato proprio sulle
cinquecentododici coppie su cui si calcola la correlazione, e ne ha imparato
anche qualche somiglianza casuale. Lo conferma l'ultima riga, in cui il
proiettore descrive esempi che non ha mai visto: lì la diagonale torna a
$0{,}92$, e il valore fuori diagonale sale appena, da $0{,}01$ a $0{,}03$.

L'errore più comune è aspettarsi che la diagonale arrivi a uno. La diagonale
deve invece salire quanto il rumore consente, e in una situazione reale sono le
trasformazioni scelte da noi a fissare quel tetto. In questo esempio il tetto
è raggiunto fin dall'inizio, e l'ottimizzazione può quindi migliorare soltanto
il valore fuori diagonale.

## La quarta: ricostruire

L'ultima famiglia non chiede al modello di riconoscere né di confrontare: gli
copre un pezzo del dato e gli chiede di ricostruirlo. Qui la risposta vuota non
conviene: se tutte le immagini hanno la stessa rappresentazione, la migliore
ricostruzione possibile è l'immagine media, uguale per tutte, e la perdita
resta grande quanto la dispersione delle immagini intorno a quella media,
mentre chi sfrutta la parte scoperta per ricostruire quella coperta la fa
scendere. Ne segue che [il collasso completo non è un minimo di questa
perdita]{.pt-matita}.

La famiglia si chiama **generativa mascherata**, ed è già comparsa due
volte: sul testo, con l'esercizio di BERT, in {doc}`GPT, BERT, T5: tre esercizi
di pre-addestramento </Transformers/multimodalita>`, e sulle immagini, con il
MAE, in {doc}`Imparare a vedere senza etichette
</VisioneArtificiale/senza-etichette>`. A impedire il collasso, in questo caso,
è il compito stesso, perché per ricostruire un dato specifico bisogna averlo
descritto in modo specifico. Resta però una scorciatoia di natura diversa: se
la parte coperta è piccola, la si ricava da ciò che le sta intorno senza capire
la scena, e per questo il MAE copre i tre quarti dell'immagine.

Rispetto alle altre tre, la famiglia generativa ha anche un difetto: la perdita
si misura sul dato grezzo. Ricostruire i pixel obbliga il modello a dedicare
parte della sua capacità anche al granello di polvere e al riflesso, cioè a
dettagli che nessuno potrebbe indovinare e che non interessano a nessuno. Da
questa obiezione parte la JEPA di LeCun, un'architettura che invece dei pixel
prova a prevedere la rappresentazione del pezzo coperto, descritta per esteso
in {doc}`La via di LeCun </WorldModels/jepa>`.

## Una rinuncia annunciata, e chi l'ha firmata

In {doc}`Le quattro rinunce </ModelliEnergia/paesaggi-di-oggi>` compare
l'elenco che Yann LeCun ripete nelle sue conferenze, e una delle quattro
rinunce chiede di abbandonare i metodi contrastivi in favore di quelli
regolarizzati. Nei termini delle quattro famiglie vuol dire smettere di
mostrare al modello dei controesempi da respingere, e costruirlo invece in modo
che non possa dire di sì a tutto.

I metodi regolarizzati sono la terza famiglia, e LeCun è fra gli autori sia di
Barlow Twins sia di VICReg. Chi ha enunciato la rinuncia ne ha quindi scritto
anche l'attuazione: questo non la rende né più né meno fondata, ma spiega
perché quella voce del suo elenco non fosse una previsione generica.

La rinuncia è una scommessa, e se sia giusta resta una questione aperta. Chi la
sostiene osserva che al crescere della complessità del dato, e soprattutto sul
video, le risposte possibili diventano così tante che nessuna quantità di
controesempi basterebbe a vincolare il modello. Chi non la condivide ribatte che
nel frattempo i metodi contrastivi hanno prodotto rappresentazioni che si usano
ovunque, come quella che {doc}`CLIP </VisioneLinguaggio/allineare-due-spazi>`
costruisce fra immagini e testo.

## Le quattro famiglie in una tabella

| famiglia | il pretesto | che cosa impedisce la risposta vuota | dove sta la difficoltà |
|---|---|---|---|
| contrastiva (respingere) | ritrovare il gemello fra molti rivali | una forza che allontana | nella scelta delle trasformazioni, cioè di che cosa conta come «la stessa foto» |
| distillazione (rendere le due reti diverse) | indovinare che cosa dice l'altra rete | un’asimmetria fra i due rami | nel come le due reti sono fatte diverse |
| riduzione di ridondanza (vincolare le statistiche) | accordo fra due viste, coordinate scorrelate | un vincolo sulle coordinate scritto nella perdita | nella scelta di quali statistiche vincolare |
| generativa mascherata (ricostruire) | rifare il pezzo coperto | il compito stesso | in quanta informazione si toglie |

L'ultima colonna mostra che [costruire un pretesto vuol dire decidere dove
mettere la difficoltà]{.pt-matita}, e che ognuna delle quattro famiglie la
mette in un posto diverso: nella scelta delle trasformazioni, che spetta a noi,
nella forma dell'architettura, in una condizione scritta nella perdita, oppure
nella quantità di informazione nascosta. Nessuna di queste scelte è migliore in
assoluto: ciascuna si adatta meglio a un certo tipo di dato, e a quanto siamo
disposti a decidere noi nel costruire il compito.

## Un avvertimento sulle tassonomie

Le famiglie si possono contare in più di un modo. Il criterio adottato qui è
ciò che impedisce la risposta vuota, cioè la terza colonna della tabella, e con
questo criterio le famiglie sono quattro. La colonna di destra, «dove sta la
difficoltà», è invece l'asse usato in {doc}`Imparare a vedere senza etichette
</VisioneArtificiale/senza-etichette>`. In {doc}`Tre famiglie per imparare
senza etichette </WorldModels/jepa>` il criterio è un altro ancora, cioè dove
avviene la previsione: il modello può ricostruire il dato (i pixel, i token),
avvicinare le rappresentazioni delle coppie compatibili allontanando le altre,
oppure prevedere la rappresentazione del pezzo coperto. Con questo criterio le
famiglie sono tre (generativa, contrastiva e predittiva), e la terza, quella
che predice nello spazio delle rappresentazioni, qui non compare affatto,
perché non è un modo diverso di evitare il collasso.

La tassonomia in quattro famiglie e quella in tre non si contraddicono, perché
[i due assi sono indipendenti, e ogni metodo occupa una posizione su ciascuno
dei due]{.pt-matita}. Una JEPA, ad esempio, sull'asse del *dove* predice nello
spazio delle rappresentazioni, e sull'asse del *come non collassa* si affida a
un'asimmetria oppure a un vincolo sulle statistiche. Quando due elenchi contano
un numero diverso di famiglie, quasi sempre nessuno dei due sbaglia: i due
elenchi classificano gli stessi metodi secondo assi diversi.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Quasi ogni esercizio inventato si può vincere senza aver capito niente,
  descrivendo tutto allo stesso modo. Questa risposta vuota è il collasso, e le
  famiglie di metodi si distinguono per il modo in cui lo impediscono, non per
  il nome che portano.
- Respingere: accanto alla risposta giusta si mettono molte risposte sbagliate,
  i negativi, e chi descrive tutto allo stesso modo perde, perché non sa più
  distinguere la giusta dalle sbagliate. Il metodo funziona, ma servono migliaia
  di negativi, da elaborare uno per uno.
- Rendere le due reti diverse: non ci sono negativi, ma le due reti non sono
  intercambiabili. Una impara, mentre l'altra fa da insegnante e in quel passo
  non si corregge. Qui il punteggio non vieta la risposta vuota, anzi la
  premierebbe: a tenerla lontana è il modo in cui le due reti si correggono, una
  sì e l'altra no. Anche questo metodo funziona, ma la spiegazione è arrivata
  dopo il risultato.
- Vincolare le statistiche: si compila una scheda con otto caselle e si
  chiedono due cose insieme, la somiglianza e la varietà. La somiglianza vuole
  che due ritagli della stessa foto diano la stessa scheda; la varietà vuole
  che le otto caselle dicano otto cose diverse. Le due richieste fermano due
  errori diversi. La somiglianza ferma la risposta vuota, in cui ogni casella
  scrive sempre lo stesso numero, perché nel conto le caselle bloccate non
  valgono come somiglianti (altri metodi aggiungono una richiesta apposta, che
  ogni casella vari); la varietà ferma la scheda che dice otto volte la stessa
  cosa. In tutti e due i casi la penalità è scritta nel punteggio. L'idea viene
  dalla neurofisiologia degli anni Sessanta.
- Ricostruire: si copre un pezzo del dato e si chiede di ricostruirlo. Qui la
  risposta vuota non aiuta, perché per ricostruire *quella* foto bisogna averla
  descritta in modo specifico. Bisogna però coprire molto, perché un buco
  piccolo si riempie guardando ciò che gli sta intorno, senza capire niente. Il
  difetto di questa famiglia è un altro: il modello spreca fatica su dettagli
  che nessuno può indovinare.
- Un programma di una cinquantina di righe mostra il vincolo all'opera: le
  caselle smettono di ripetersi (il numero che misura la ridondanza crolla da
  $0{,}70$ a $0{,}01$), mentre la somiglianza fra le due schede resta dov'era,
  perché era già al massimo che il disturbo consentiva.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Le famiglie auto-supervisionate si classificano meglio secondo il modo in cui
  evitano il collasso che secondo il pretesto: repulsione (contrastivi),
  asimmetria architetturale (distillazione), vincolo esplicito sulle
  statistiche dell'embedding (regolarizzati), specificità del bersaglio
  (generativi mascherati). Si riconoscono dal valore che la perdita assume
  sulla soluzione costante: $\log K$ per l'InfoNCE con $K$ candidati, cioè
  quello della scelta a caso; $0$ per BYOL e SimSiam, se la perdita si scrive
  come distanza, cioè un minimo globale che solo la dinamica evita; $D$ per
  Barlow Twins, dovuto interamente al termine di invarianza; per la
  ricostruzione, infine, la varianza del dato (sul testo, l'entropia dei token
  presi singolarmente), perché la previsione migliore diventa la media.
- Distillazione: stop-gradient sul ramo insegnante, testa di predizione sul
  solo ramo studente (BYOL e SimSiam; DINO non ne ha), insegnante come media
  mobile dello studente (BYOL, DINO; in SimSiam pesi condivisi), e in DINO
  centratura e affilatura dell'uscita dell'insegnante. La spiegazione del
  perché la dinamica eviti il collasso è arrivata dopo, su modelli lineari
  semplificati {cite}`tian2021understanding`.
- Barlow Twins {cite}`zbontar2021barlow`: si standardizzano le rappresentazioni
  sul batch, si costruisce la cross-correlazione $\mathbf{C} =
  \frac{1}{N}(\mathbf{Z}^A)^\top \mathbf{Z}^B$ e la si porta verso l'identità.
  La diagonale a uno esprime l'invarianza, la parte fuori diagonale a zero la
  riduzione di ridondanza. I due termini escludono due collassi diversi.
  L'invarianza esclude l'uscita costante: la standardizzazione manda
  $\mathbf{C}$ a zero, e quel termine vale $D$. La ridondanza esclude le
  coordinate tutte uguali: ogni elemento di $\mathbf{C}$ vale allora lo stesso
  numero $\rho$ della diagonale, e il termine vale $\lambda D(D-1)\rho^2$, cioè
  $D(D-1)$ elementi grandi quanto quelli della diagonale, mentre coordinate
  scorrelate darebbero, su un batch di $N$ esempi, elementi dell'ordine di
  $1/\sqrt{N}$, e quindi un valore circa $N\rho^2$ volte più piccolo: con $N =
  2048$ e $\rho$ vicino a uno, circa duemila volte. Nel lavoro originale
  $\lambda = 5 \cdot 10^{-3}$, $D = 8192$ e $N = 2048$: con $N < D$ la matrice
  $\mathbf{C}$ ha rango al più $N - 1$, l'identità non è raggiungibile e la
  perdita agisce da penalità.
- VICReg {cite}`bardes2022vicreg`: varianza, invarianza, covarianza. Il
  termine di varianza mantiene la deviazione standard di ogni coordinata sopra
  una soglia, con una *hinge* che penalizza solo i valori sotto la soglia;
  il meccanismo anti-collasso è quindi esplicito, e non un bias implicito
  dell'architettura. I due rami non devono condividere i pesi né essere l'uno
  la media mobile dell'altro, e possono avere architetture o ingressi diversi.
- SwAV {cite}`caron2020swav`: a partire dalla rappresentazione di una vista si
  predice l'assegnazione dell'altra ai prototipi, con equipartizione fra i
  prototipi come vincolo anti-collasso ($\mathbf{Q}\mathbf{1}_N =
  \tfrac{1}{J}\mathbf{1}_J$, $\mathbf{Q}^\top\mathbf{1}_J =
  \tfrac{1}{N}\mathbf{1}_N$, risolto con Sinkhorn-Knopp). Sta a cavallo fra i
  contrastivi e i metodi che vincolano le statistiche.
- Nell'esperimento con otto coordinate ridondanti la parte fuori diagonale
  scende da $0{,}70$ a $0{,}01$, mentre la diagonale parte già dal tetto
  imposto dal rumore delle viste, $1/(1+\sigma^2) = 0{,}92$ con $\sigma =
  0{,}3$, che non è un limite dell'ottimizzazione. Il valore $0{,}93$ raggiunto
  dopo seicento passi supera quel tetto di un centesimo, perché il proiettore
  si è adattato alla correlazione empirica delle cinquecentododici coppie:
  applicato a esempi nuovi, lo stesso proiettore torna a $0{,}92$. La diagonale
  non deve tendere a uno in assoluto, ma al massimo che le trasformazioni
  consentono.
- I metodi regolarizzati attuano la rinuncia ai metodi contrastivi che compare
  nell'elenco di LeCun discusso in
  {doc}`Le quattro rinunce </ModelliEnergia/paesaggi-di-oggi>`, e LeCun è fra
  gli autori di Barlow Twins e di VICReg. La scommessa è che sul video nessuna
  quantità di negativi basti; la questione resta aperta.
```

`````

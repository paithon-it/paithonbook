---
titolo_ricerca: "Video in tempo reale: Self Forcing, KV cache e mondi"
descrizione: "Come un modello video passa dal clip intero al flusso di
  fotogrammi: attenzione causale a blocchi, exposure bias, Diffusion Forcing,
  CausVid, Self Forcing, KV cache che scorre, e come un video diventa un mondo
  che risponde ai comandi."
---
# Generare mentre il video scorre: tempo reale e mondi

Premi la freccia a destra, e il personaggio di un videogioco deve fare un
passo. Su una console il fotogramma che mostra il passo arriva subito, senza
che tu avverta un'attesa. Un generatore di video che usa l’{doc}`attenzione
tridimensionale piena </GenerazioneVideo/spazio-e-tempo>` ti mostrerebbe il
passo soltanto alla fine del clip intero, perché ripulisce dal rumore tutti i
fotogrammi insieme e non ne mostra nessuno finché non sono pronti tutti. Nel
lavoro che ha introdotto CausVid, un generatore di questo tipo impiega 219
secondi per 128 fotogrammi, mentre una sua versione che li produce uno dopo
l'altro comincia a mostrarli dopo 1,3 secondi {cite}`yin2025slow`. Per guardare
un video, aspettare la fine del clip è accettabile; per giocarci dentro no,
perché il fotogramma successivo dipende da un tasto che non hai ancora premuto.

Per far uscire il video fotogramma dopo fotogramma bisogna cambiare l'ordine in
cui il modello genera i fotogrammi, il modo in cui lo si addestra, il numero di
passi di diffusione e la memoria del passato che il modello conserva.
Aggiungendo i comandi di chi gioca si ottiene il mondo interattivo che
{doc}`la sezione su Genie e sui mondi da giocare
</WorldModels/simulatori-e-dibattito>` ha già raccontato; ciò che interessa ora
sono i meccanismi che lo rendono possibile a ogni fotogramma.

## Il fotogramma prima del clip: la fattorizzazione causale

In un generatore bidirezionale tutti gli $F'$ fotogrammi latenti, cioè i
fotogrammi compressi dall’{doc}`autoencoder video
</GenerazioneVideo/comprimere-il-tempo>`, si ripuliscono insieme. A ogni passo
di diffusione ciascun token (una porzione di fotogramma latente, l'unità che il
{doc}`Transformer di diffusione </ModelliDiffusione/diffusion-transformer>`
elabora) guarda tutti gli altri, quelli del passato e quelli del futuro. Di
conseguenza nessun fotogramma è definitivo finché i passi non sono terminati su
tutta la sequenza, e per generare anche un solo fotogramma il modello deve
elaborare l'intera sequenza, futuro compreso {cite}`yin2025slow`.

Per poter mostrare il fotogramma $i$ appena è pronto, si scompone la
probabilità del video intero in un prodotto di probabilità condizionate: una
per ogni fotogramma, ciascuna condizionata al passato. È la regola della
catena, la stessa con cui un modello linguistico genera una parola dopo
l'altra:

$$
p\big(\mathbf{x}^{1:F'}\big) =
\prod_{i=1}^{F'} p\big(\mathbf{x}^{i} \mid \mathbf{x}^{<i}\big),
$$

dove $\mathbf{x}^{i}$ è il fotogramma latente $i$ e $\mathbf{x}^{<i}$ indica i
fotogrammi che lo precedono. Ciascun fattore è a sua volta un processo di
diffusione: il fotogramma $i$ parte dal rumore e si ripulisce in $T$ passi,
condizionato al passato già generato {cite}`huang2025self`.

Spesso il fattore non è un singolo fotogramma ma un blocco di $k$ fotogrammi
latenti. Dentro un blocco l'attenzione resta bidirezionale, mentre fra un blocco
e l'altro è causale: i fotogrammi di un blocco guardano quelli dei blocchi
precedenti, ma non quelli dei successivi. Questo schema prende il nome di
**attenzione causale a blocchi** (*block-wise causal attention*). CausVid usa
blocchi di cinque fotogrammi latenti, tanti quanti il suo autoencoder ne
decodifica insieme {cite}`yin2025slow`; Self Forcing prova blocchi di tre
fotogrammi e di uno solo {cite}`huang2025self`.

`````{tab} Elementare
Il blocchetto animato, quello che si sfoglia col pollice per vedere un disegno
muoversi, si può riempire in due modi. Il primo è quello dei generatori
bidirezionali. Tutte le pagine stanno insieme sul tavolo, coperte di macchie, e
il disegnatore le ripassa tutte, una dopo l'altra, per cinquanta volte. A ogni
ripassata guarda ciascuna pagina insieme alle altre, anche a quelle che vengono
dopo, e per questo il blocchetto finito è coerente dall'inizio alla fine.
Finché però non ha ripassato per l'ultima volta anche l'ultima pagina, sul
tavolo non c'è nessuna pagina pulita da mostrare. Per un film questo non è un
problema; per un gioco sì, perché la pagina successiva dipende da un tasto che
il giocatore non ha ancora premuto, e quindi non può essere già sul tavolo.

Il secondo modo è quello di chi disegna davvero un blocchetto. Comincia dalla
prima pagina e procede per blocchi di poche pagine: lavora su un blocco alla
volta e, con poche ripassate, lo porta dalle macchie al disegno, finché è
pulito e si può mostrare. Mentre disegna guarda soltanto i blocchi già finiti,
mai quelli che verranno; dentro il blocco a cui sta lavorando, invece, le
pagine si guardano fra loro, perché sono ancora insieme sul tavolo. Per non
dover rileggere tutto da capo a ogni blocco nuovo, tiene accanto un taccuino (è
la KV cache, la stessa dei {doc}`modelli linguistici </Transformers/llm>`):
quando una pagina è finita, la rilegge una volta, ormai pulita, e annota sul
taccuino ciò che serve a consultarla.

Questo modo, però, ha i suoi svantaggi. Il primo è l'attesa: il pubblico vede
un blocco solo quando è pulito, quindi la prima immagine arriva dopo che è
finito il primo blocco intero, e tanto più tardi quanto più il blocco è grande.
Il secondo riguarda la qualità. Chi disegna guardando solo il passato non può
correggere una pagina guardando quella successiva, come permetteva il tavolo
con tutte le pagine; per questo, a parità di allenamento, i blocchetti vengono
un po’ peggio, e una pagina venuta storta resta nel taccuino, sotto gli occhi di
quelle che seguono.
`````

`````{tab} Superiore
Nell'attenzione bidirezionale ogni token vede tutti gli $N = F'S$ token della
sequenza, e la latenza del primo fotogramma coincide con il tempo necessario a
generare il clip intero, cioè con $T$ passi della rete sull'intera sequenza.
L'attenzione causale a blocchi di CausVid restringe i collegamenti mediante una
maschera additiva $\mathbf{M}$, che si somma ai punteggi prima della softmax
come la {doc}`maschera causale </Transformers/attenzione>` dei modelli
linguistici:

$$
M_{i,j} =
\begin{cases}
0 & \text{se } \lfloor j/k \rfloor \le \lfloor i/k \rfloor,\\
-\infty & \text{altrimenti,}
\end{cases}
$$

dove $i$ e $j$, numerati a partire da zero, sono l'indice del fotogramma
latente che guarda e quello del fotogramma guardato (ogni elemento della
maschera vale per tutti gli $S$ token del fotogramma), e $k$ è il numero di
fotogrammi latenti in un blocco. Lo zero lascia invariato il punteggio, mentre
$-\infty$ rende nullo, dopo la softmax, il peso del collegamento. Ne segue che
dentro un blocco l'attenzione resta bidirezionale, mentre fra blocchi diversi è
causale. L'articolo scrive la stessa maschera come funzione indicatrice, che
vale 1 dove il collegamento è ammesso e 0 dove è vietato {cite}`yin2025slow`.

In inferenza, per ogni blocco si eseguono i $T$ passi di denoising usando le
query, le chiavi e i valori del blocco corrente e, per i blocchi precedenti, le
chiavi e i valori letti dalla cache. Terminati i passi, una passata a $t = 0$
sul blocco ormai pulito ne calcola chiavi e valori e li scrive nella cache
{cite}`yin2025slow`. La cache contiene quindi soltanto chiavi e valori
calcolati su fotogrammi puliti, come la {doc}`KV cache dei modelli
linguistici </Transformers/llm>`.

Questo schema ha due limiti. Il primo riguarda la latenza, che non può scendere
sotto una soglia minima: i fotogrammi di un blocco si ripuliscono insieme,
quindi nessun pixel può uscire prima che sia terminato il primo blocco. In
CausVid il vincolo dipende anche dal VAE, che decodifica a blocchi di cinque
fotogrammi latenti, corrispondenti a sedici fotogrammi di video. È il rapporto
che l'articolo indica, sedici fotogrammi per cinque latenti, ma la regola
$F' = 1 + (F-1)/c_t$ del VAE causale non lo produce per nessun $c_t$ intero:
con $F' = 5$ la regola dà $F = 1 + 4c_t$, che è sempre un numero dispari,
mentre sedici è pari.

Il secondo limite riguarda la qualità, che la restrizione al passato riduce: i
modelli di diffusione causali in generale rendono meno di quelli
bidirezionali, e l'errore commesso in un blocco entra nel contesto dei blocchi
successivi {cite}`yin2025slow`.
`````

Il tempo reale si valuta con due grandezze: la latenza del primo fotogramma e
il numero di fotogrammi al secondo che il modello riesce a sostenere dopo, cioè
la sua frequenza. Le due grandezze sono in conflitto: raggruppare i fotogrammi
in blocchi aumenta la frequenza, ma allunga la latenza. La frequenza aumenta
perché la rete esegue meno passate, ciascuna su un numero maggiore di token che
la GPU elabora in parallelo; la latenza si allunga perché prima che esca
qualcosa bisogna terminare un blocco intero. Self Forcing misura
le due varianti sulla stessa GPU H100: con blocchi di tre fotogrammi latenti
ottiene 17,0 fotogrammi al secondo e 0,69 secondi di latenza, con un
fotogramma alla volta 8,9 fotogrammi al secondo e 0,45 secondi
{cite}`huang2025self`.

Il modello di Self Forcing produce video a 16 fotogrammi al secondo, quindi
soltanto la prima variante genera più fotogrammi al secondo di quanti ne
servano per guardare il video. Con lo stesso criterio CausVid resta sotto il
tempo reale, perché sostiene 9,4 fotogrammi al secondo su video a 12. I suoi
autori lo dichiarano: la loro implementazione arriva a circa 10 fotogrammi al
secondo, e alcune ottimizzazioni ulteriori (compilazione, quantizzazione,
parallelismo) potrebbero portarla al tempo reale {cite}`yin2025slow`.

## Imparare dal proprio passato: exposure bias e tre regimi di addestramento

Un modello causale va addestrato a continuare un video. Il modo più semplice
consiste nel dargli come passato il video vero: per ogni fotogramma, il
contesto è formato dai fotogrammi precedenti presi dai dati. Durante l'uso,
però, il contesto è formato dai fotogrammi che il modello stesso ha generato,
con i loro piccoli errori, e l'errore commesso su un fotogramma diventa parte
dell'ingresso del successivo. Questa differenza fra addestramento e uso è
quella che la sezione sulla traduzione automatica ha chiamato {doc}`exposure
bias </NaturalLanguageProcessing/seq2seq-traduzione>`: là l'errore riguardava
una parola, qui riguarda un fotogramma intero. Chen e colleghi osservano che,
oltre l'orizzonte di addestramento (la lunghezza delle sequenze viste in
addestramento), i piccoli errori fra un fotogramma e l'altro si
accumulano e il modello diverge {cite}`chen2024diffusion`.

Il meccanismo si può osservare anche senza un modello di diffusione.
Consideriamo come «video» un'onda che si ripete ogni 60 fotogrammi. Il modello
la continua con la ricorrenza $x_{i+1} = 2\cos(\omega)\,x_i - x_{i-1}$, che per
una sinusoide di frequenza $\omega$ è esatta; il modello però usa un valore di
$\omega$ stimato il 2% troppo alto:

```python
import numpy as np

# Un "video" è un'onda. Il modello continua con la ricorrenza
# x[i+1] = 2 cos(w) x[i] - x[i-1], con una frequenza stimata il 2% troppo alta.
n = 300
omega = 2 * np.pi / 60
c = 2 * np.cos(1.02 * omega)                       # il modello
c_vero = 2 * np.cos(omega)                         # la dinamica vera
x = np.sin(omega * np.arange(n))                   # il video vero

# addestramento: ogni passo parte dal passato vero
errore_vero = np.abs(c * x[1:-1] - x[:-2] - x[2:]).mean()

# uso: ogni passo parte dai fotogrammi che il modello ha già prodotto
y = list(x[:2])
for i in range(2, n):
    y.append(c * y[-1] - y[-2])
y = np.array(y)
# lo sbaglio di ogni passo, quando il passato è quello del modello
sbagli = np.abs((c - c_vero) * y[1:-1])
distanza = np.abs(y - x)

print(f"errore di un passo, passato vero:    {errore_vero:.5f}")
print(f"errore di un passo, passato proprio: {sbagli.mean():.5f}")
for i in (10, 50, 100, 200, 299):
    print(f"distanza dal video vero al fotogramma {i:3d}: {distanza[i]:.5f}")
somma = sbagli.sum()
rapporto = distanza[299] / errore_vero
print(f"distanza finale / errore di un passo: {rapporto:.0f}")
print(f"somma degli sbagli di un passo fino al 299: {somma:.5f}")
print(f"distanza finale / somma degli sbagli: {distanza[299] / somma:.1f}")
```

```text
errore di un passo, passato vero:    0.00028
errore di un passo, passato proprio: 0.00027
distanza dal video vero al fotogramma  10: 0.00684
distanza dal video vero al fotogramma  50: 0.07281
distanza dal video vero al fotogramma 100: 0.06645
distanza dal video vero al fotogramma 200: 0.28972
distanza dal video vero al fotogramma 299: 0.59298
distanza finale / errore di un passo: 2095
somma degli sbagli di un passo fino al 299: 0.08162
distanza finale / somma degli sbagli: 7.3
```

Quando ogni passo parte dal passato vero, il modello sbaglia in media di
0,00028 e sembra eccellente. Se invece lo si lascia continuare dai propri
fotogrammi, al fotogramma 299 si trova a 0,59 dal video vero: la distanza è più
di duemila volte l'errore di un passo. La distanza sale oscillando insieme
all'onda, ed è per questo che al fotogramma 100 è più piccola che al 50.

Eppure l'errore del singolo passo è rimasto lo stesso: sul passato generato dal
modello vale 0,00027. Nemmeno la somma degli errori spiega la distanza, perché
fino al fotogramma 299 gli errori di un passo, sommati, danno 0,082, e la
distanza finale è 7,3 volte maggiore. La ragione è che l'errore di un passo non
resta dove è nato: il fotogramma leggermente sbagliato diventa il passato del
successivo, e la ricorrenza lo trascina avanti insieme all'onda. Il modello
prosegue così con un'onda appena più veloce di quella vera, che a ogni
fotogramma accumula un piccolo anticipo di fase; l'anticipo non si riassorbe
più, e lo sfasamento cresce con il tempo.

In un modello vero la situazione è anche peggiore, perché un passato mai visto
in addestramento fa aumentare anche l'errore del singolo passo. La ricorrenza
dell'esempio è lineare e non mostra questo effetto: dice come l'errore si
propaga, non quanto cresce in un modello vero.

Durante l'addestramento il contesto si può costruire in tre modi, messi a
confronto nella {numref}`fig-video-tre-forcing`. Nel *teacher forcing* il
contesto è il video vero e pulito. In **Diffusion Forcing**
{cite}`chen2024diffusion` il contesto è ancora il video vero, ma ogni
fotogramma ha un livello di rumore indipendente da quello degli altri. In
**Self Forcing** {cite}`huang2025self` il contesto è generato dal modello
stesso, con la cache, esattamente come accadrà durante l'uso; il video intero,
poi, non si confronta con video registrati, ma con quelli prodotti da un
modello bidirezionale già addestrato, il maestro.

```{figure} ../figures/video-tre-forcing.svg
:name: fig-video-tre-forcing
:alt: "Tre righe, una per regime di addestramento autoregressivo. In ogni riga quattro fotogrammi di contesto, da x1 a x4, precedono il fotogramma x5 da ripulire. Prima riga, teacher forcing: il contesto è il video vero, in teal, tutto pulito, e la perdita si calcola fotogramma per fotogramma. Seconda riga, Diffusion Forcing: il contesto è ancora il video vero, ma ogni fotogramma ha un livello di rumore indipendente, 0,3, 0,7, 0,1 e 0,5, reso con un'ombreggiatura ocra più o meno densa, e la perdita si calcola fotogramma per fotogramma. Terza riga, Self Forcing: il contesto è generato dal modello stesso, in terracotta, con frecce che collegano ogni fotogramma al successivo come in un rollout, e la perdita, segnata da una parentesi in terracotta, riguarda il video intero, confrontato con i video del maestro bidirezionale."
:width: 100%

Che cosa vede il modello come passato mentre impara a ripulire un fotogramma,
nei tre regimi: video vero e pulito, video vero con rumore indipendente per
fotogramma, video generato dal modello stesso.
```

`````{tab} Elementare
Il disegnatore di blocchetti impara da un insegnante, che gli mostra un film
vero pagina per pagina: ogni volta gli lascia sotto gli occhi una pagina presa
dal film, e il disegnatore disegna quella che viene dopo. Il metodo è comodo,
perché l'insegnante conosce in anticipo tutti gli esercizi (il passato è già
scritto nel film) e può assegnarli tutti insieme sul tavolo. È il *teacher
forcing* della traduzione automatica, in cui il passato lo impone l'insegnante.

Poi il disegnatore va in scena, e nessuno gli fornisce più pagine vere: deve
continuare dalle proprie. Una linea un po’ storta alla pagina 4 diventa il
punto di partenza della pagina 5, e il disegnatore, che a lezione non ha mai
visto una pagina così, disegna una pagina 5 storta, sia per ciò che ha
ereditato sia per un errore suo. Il blocchetto prende una piega, che cresce
man mano che si va avanti. [A lezione ha visto solo passati perfetti, e il
passato storto, quando arriva, è per lui una situazione che non
conosce]{.pt-matita}: questa differenza si chiama *exposure bias*.

Il primo rimedio è *Diffusion Forcing*. Durante le lezioni l'insegnante sporca
le pagine vere con macchie di intensità diversa da pagina a pagina, per cui una
pagina quasi pulita può stare accanto a una quasi illeggibile. Il disegnatore
impara così a continuare da un passato di qualità variabile, e a non fidarsi
ciecamente della pagina precedente.

In scena, poi, può guardare le proprie pagine finite attraverso un velo
leggero di macchie, che non le cambia: in questo modo i loro piccoli difetti
pesano meno, e il blocchetto resta coerente più a lungo. Davanti a sé, invece,
può tenere più pagine nuove ancora sporche e ripassarle insieme, ciascuna
guardando soltanto quelle che la precedono: la prossima è già quasi pulita e
le seguenti sono via via più macchiate, perché sul futuro vicino si è più
sicuri che sul futuro lontano. Il passato su cui il
disegnatore impara, però, resta quello vero, soltanto macchiato: non è ancora
prodotto dalla sua mano.

Il secondo rimedio, *Self Forcing*, fa esercitare il disegnatore nelle stesse
condizioni della scena. Il disegnatore compone un blocchetto intero a partire
dalla prima pagina, con le proprie pagine come passato e il taccuino aperto
accanto. Solo alla fine un giudice esamina i suoi blocchetti finiti, con le
loro pieghe, e valuta quanto, presi tutti insieme, somiglino a quelli di un
maestro: un disegnatore lento e bravo, che lavora con tutte le pagine
sul tavolo. Per queste lezioni non serve nessun film vero, perché il termine di
paragone sono i blocchetti del maestro.

Per ogni blocchetto si estrae a sorte il numero di ripassate da dare alle
pagine, da una a quattro. Dopo il giudizio il disegnatore corregge la propria
mano soltanto sull'ultima ripassata di ogni pagina, quella che l'ha resa
pulita. Le ripassate precedenti e le pagine già annotate nel taccuino restano
escluse dalla correzione, perché ripercorrere a ritroso tutta la catena
richiederebbe troppa memoria.

Questo esercizio sembra lento, perché ora le pagine si fanno una dopo l'altra,
mentre l'insegnante, con gli esercizi già pronti, lavorava su un unico tavolo.
Con quattro ripassate e la correzione limitata all'ultima, però, una lezione
dura quanto una del vecchio metodo.

Nessun rimedio, comunque, elimina del tutto le pieghe. Le lezioni si fanno su
blocchetti di lunghezza fissa, e in un blocchetto molto più lungo le pieghe
finiscono per tornare: servono allora altri accorgimenti, come quelli che
riguardano il taccuino.
`````

`````{tab} Superiore
Indichiamo con $\mathbf{x}^i_t = (1-t)\,\mathbf{x}^i_0 +
t\,\boldsymbol{\epsilon}^i$ il fotogramma $i$ al livello di rumore $t$, nella
convenzione del libro, e con $\mathbf{v}_\theta$ la rete. Nel teacher forcing
ogni fotogramma si ripulisce condizionato al passato vero e pulito:

$$
\mathcal{L}_{\mathrm{TF}} = \sum_{i} \mathbb{E}_{t,\boldsymbol{\epsilon}^i}
\Big\| \mathbf{v}_\theta\big(\mathbf{x}^i_t,\, t \mid \mathbf{x}^{<i}_0\big)
- \big(\boldsymbol{\epsilon}^i - \mathbf{x}^i_0\big) \Big\|^2 ,
$$

dove $\mathbf{x}^{<i}_0$ sono i fotogrammi veri. Tutti i fattori si calcolano
in parallelo sul video intero, grazie a una maschera d'attenzione costruita
appositamente {cite}`huang2025self`. Il confronto, però, avviene fra
distribuzioni fotogramma per fotogramma, e con un passato di cui il modello non
disporrà durante l'uso.

Diffusion Forcing {cite}`chen2024diffusion` assegna a ogni fotogramma un
livello di rumore indipendente $t_i$, estratto a caso, e anche il contesto è
rumoroso, ai rispettivi livelli:

$$
\mathcal{L}_{\mathrm{DF}} = \mathbb{E}_{t_1,\dots,t_{F'},\boldsymbol{\epsilon}}
\sum_{i} \Big\| \mathbf{v}_\theta\big(\mathbf{x}^i_{t_i},\, t_i \mid
\mathbf{x}^{<i}_{t_{<i}}\big)
- \big(\boldsymbol{\epsilon}^i - \mathbf{x}^i_0\big) \Big\|^2 .
$$

Fra le possibili sequenze di livelli ci sono i due casi estremi da cui Chen e
colleghi partono. Il termine $i$ del teacher forcing corrisponde alla sequenza
con $t_j = 0$ per $j < i$, che cambia da un termine all'altro e non è la stessa
per tutta la perdita; la diffusione su un clip intero, con un livello unico,
corrisponde alla sequenza con tutti i $t_i$ uguali. Gli autori scrivono la
perdita con la predizione del rumore e mostrano che essa ottimizza una
riponderazione di un ELBO e, sotto opportune condizioni, un limite inferiore
della verosimiglianza per ogni sequenza di livelli.

In campionamento, un contesto con rumore leggero ($0 < t \ll 1$) stabilizza i
rollout oltre l'orizzonte di addestramento. Una matrice dei livelli, con una
riga per ogni passo e una colonna per ogni fotogramma, permette anche il
campionamento a zig-zag, in cui il futuro vicino è più ripulito di quello
lontano.

Self Forcing {cite}`huang2025self` elimina il contesto vero. Per ogni campione
genera il video con un rollout autoregressivo che usa la cache, eseguendo il
modello a $T$ passi,

$$
\hat{\mathbf{x}}^{i} = G_\theta\big(\boldsymbol{\epsilon}^i \mid
\hat{\mathbf{x}}^{<i}\big),
$$

dove $G_\theta$ è la composizione dei $T$ passi di denoising (ciascuno stima il
fotogramma pulito e lo riporta, con rumore nuovo, al livello successivo) e il
contesto $\hat{\mathbf{x}}^{<i}$ proviene dalla cache dei fotogrammi già
generati. Per ogni sequenza si estrae a caso il numero di passi da eseguire, da
1 a $T$, e il gradiente attraversa soltanto l'ultimo passo di ciascun
fotogramma. La cache è staccata dal grafo di calcolo, quindi il
gradiente non risale ai fotogrammi precedenti. La perdita confronta le
distribuzioni del video intero,

$$
\mathcal{L}_{\mathrm{SF}} =
\mathrm{Div}\Big(p_\theta\big(\mathbf{x}^{1:F'}\big)
\,\Big\|\, p_{\mathrm{maestro}}\big(\mathbf{x}^{1:F'}\big)\Big),
$$

dove $p_\theta$ è la distribuzione dei video generati, $p_{\mathrm{maestro}}$
quella di un modello bidirezionale già addestrato e $\mathrm{Div}$ una
divergenza. Questa può essere la KL inversa di DMD (*distribution matching
distillation*), la divergenza di Fisher di SiD (*score identity distillation*)
o la divergenza di Jensen-Shannon approssimata da una GAN, sempre calcolata fra
le due distribuzioni diffuse a uno stesso livello $t$.

Nell'articolo il secondo termine è scritto come la distribuzione dei dati, ma
nessuna delle tre varianti usa video registrati. Con DMD e SiD la
distribuzione di riferimento è rappresentata dal punteggio di un modello
bidirezionale (il Wan 2.1 da 14 miliardi di parametri per DMD; per SiD il Wan
2.1 da 1,3 miliardi da cui parte il modello causale), e l'addestramento non usa
alcun video; con la GAN, il discriminatore distingue i video generati da 70.000
video prodotti dal modello da 14 miliardi {cite}`huang2025self`. Il confronto
sul video intero sostituisce così quello fotogramma per fotogramma del teacher
forcing (TF) e di Diffusion Forcing (DF). Anche CausVid usa DMD, ma la
distribuzione che ottimizza è quella delle uscite prodotte alla maniera di
Diffusion Forcing, che si discosta da quella dell'inferenza
{cite}`huang2025self`.

Il rollout è sequenziale, mentre TF e DF elaborano il video intero in parallelo
grazie alle maschere. Ciononostante un'iterazione di Self Forcing costa quanto
una di TF o di DF, perché dentro ogni blocco i token si elaborano comunque in
parallelo, e perché le maschere speciali hanno a loro volta un costo. Con DMD
la fase di Self Forcing, sul modello da 1,3 miliardi di parametri, converge in
circa 1,5 ore su 64 H100 {cite}`huang2025self`. Gli autori dichiarano di
essersi ispirati alle tecniche per le reti ricorrenti che già srotolavano la
generazione durante l'addestramento. Fra queste c'è MIXER di Ranzato e
colleghi, descritto nella {doc}`sezione sull'exposure bias
</NaturalLanguageProcessing/seq2seq-traduzione>`, che ottimizza una metrica
calcolata sulla frase generata dal modello stesso {cite}`huang2025self`.

Nessuno dei tre regimi elimina l'accumulo d'errore sui video molto lunghi. Self
Forcing confronta video della durata usata in addestramento, e oltre quella
durata il modello prosegue senza un bersaglio. Gli autori stessi dichiarano che
la qualità degrada su video molto più lunghi di quelli visti in addestramento,
e che il gradiente troncato può limitare le dipendenze a lungo raggio
{cite}`huang2025self`. Anche CausVid, addestrato alla maniera di Diffusion
Forcing, dichiara un degrado su durate molto lunghe {cite}`yin2025slow`, e
Krea, che parte da Self Forcing, include ancora l'accumulo d'errore fra i
problemi della generazione lunga {cite}`millon2025krea`.
`````

## Dal maestro lento allo studente veloce: la distillazione asimmetrica

Distillare un modello di diffusione vuol dire addestrare un modello veloce,
detto studente, a produrre in pochi passi ciò che un modello lento, il maestro,
produce in molti. Un modello causale di solito rende meno di uno bidirezionale,
quindi uno studente distillato da un maestro causale ne erediterebbe i limiti:
il maestro sarebbe più debole, e il suo accumulo d'errore passerebbe allo
studente. Per questo CausVid ricorre a una **distillazione asimmetrica**
(*asymmetric distillation*): il maestro è bidirezionale, mentre lo studente è
causale e lavora con pochi passi {cite}`yin2025slow`. Lo strumento che rende
simili le distribuzioni dei due modelli è la DMD, la distillazione che
confronta distribuzioni invece di traiettorie, presentata nella
{doc}`sezione sui modelli a pochi passi </ModelliDiffusione/pochi-passi>`.

`````{tab} Elementare
Il maestro è il disegnatore del tavolo pieno: tiene davanti a sé tutte le
pagine e dà cinquanta ripassate. È lento ma bravo, perché corregge ogni pagina
guardando tutte le altre. L'allievo, invece, disegna un blocco di pagine alla
volta, guardando solo il passato, e dà quattro ripassate. Per imparare dal
maestro non deve rifare le sue cinquanta ripassate. All'inizio gli si danno da
copiare pagine finite dal maestro, insieme alle macchie da cui il maestro era
partito, perché prenda la mano. Poi lo si giudica sull'insieme: gli si danno
pagine vere macchiate, con una macchia diversa per ogni blocco; lui le
ripulisce, e i blocchetti che ne escono, presi tutti insieme, devono somigliare
a quelli del maestro. In
queste lezioni l'allievo non compone ancora il blocchetto da solo a partire
dalla prima pagina, come farà in scena: è proprio questo che Self Forcing
cambia.

Il giudizio, però, non pesa tutti gli errori allo stesso modo. Se l'allievo
disegna una scena che il maestro non disegnerebbe mai, la punizione è severa;
se invece trascura un genere di scena che il maestro sa fare, la punizione è
lieve. Per questo l'allievo tende a restare nei generi che gli riescono, e i
suoi blocchetti si somigliano fra loro più di quanto si somiglino quelli del
maestro. L'allievo ha guadagnato in velocità (il suo primo blocco è pronto
in poco più di un secondo, mentre il maestro impiega più di tre minuti e mezzo
per un video di 128 fotogrammi), e in cambio ha perso un po’ di varietà.

Perché non scegliere come maestro un disegnatore che lavora già a blocchi, come
l'allievo? Perché avrebbe le stesse pieghe, e l'allievo le imparerebbe come se
fossero parte dello stile. E anche con il maestro del tavolo pieno l'allievo,
che disegna guardando solo il passato, su un blocchetto lunghissimo prende
comunque la sua piega.
`````

`````{tab} Superiore
Lo studente è un denoiser causale a blocchi con $T = 4$ passi, ai livelli di
rumore 999, 748, 502 e 247 su una scala in cui 999 corrisponde al rumore puro;
il maestro ne usa 50. L'inizializzazione è una regressione su coppie
rumore-fotogramma, ottenute integrando la ODE del maestro. Successivamente la
DMD minimizza la divergenza di Kullback-Leibler inversa fra la distribuzione
dello studente e quella del maestro; il gradiente è la differenza fra due
punteggi, quello del maestro bidirezionale e quello di un modello ausiliario
addestrato sui campioni dello studente {cite}`yin2025slow, yin2024one`.

In questa fase lo studente non genera i fotogrammi in sequenza: riceve un video
vero, reso rumoroso, come in Diffusion Forcing, a un livello estratto blocco
per blocco fra quelli dei suoi passi, e ne stima i fotogrammi puliti in una
sola passata; i quattro passi, uno dopo l'altro, servono soltanto quando
genera. Sono queste stime a entrare nel confronto fra le distribuzioni. Il
contesto resta dunque quello vero, ed è proprio la scelta che Self Forcing
sostituisce con il rollout. L'addestramento richiede circa due giorni su 64
H100. Lo studente comincia a mostrare i fotogrammi dopo 1,3 secondi e ne
sostiene 9,4 al secondo su una H100, mentre il maestro impiega 219 secondi per
128 fotogrammi {cite}`yin2025slow`.

La KL inversa è *mode-seeking*: penalizza lo studente che assegna massa di
probabilità dove il maestro non ne ha, e perdona invece quello che trascura una
parte delle mode. CausVid ne dichiara la conseguenza: una diversità ridotta,
tipica dei metodi di corrispondenza fra distribuzioni basati sulla KL inversa
{cite}`yin2025slow`. Il blog di Krea, che distilla un modello più grande con la
stessa famiglia di metodi, indica lo stesso rischio parlando di *mode collapse*
e di scarsa diversità {cite}`millon2025krea`.
`````

## La finestra che scorre: la KV cache, la memoria e il primo fotogramma

A ogni blocco la cache cresce di $S$ token per ogni fotogramma del blocco,
quindi a un certo punto bisogna decidere che cosa conservare. La memoria che
occupa si calcola come per i modelli linguistici. Per ogni token e per ogni
strato la cache conserva i due vettori che l’{doc}`attenzione
</Transformers/attenzione>` richiede: la chiave, con cui il token si fa trovare
dalle query degli altri token, e il valore, il contenuto che il token
fornisce a chi lo trova. In Wan ciascuno di questi vettori ha $d$ componenti;
con due byte per componente (il formato bf16, la virgola mobile a 16 bit) e
contando tutti gli $L$ strati del modello si ottengono $2\,d\,L \cdot 2$ byte
per token.

```python
# KV cache di un DiT video: chiavi e valori di dimensione d, per strato, in bf16
modelli = {"Wan 1.3B": (1536, 30), "Wan 14B": (5120, 40)}   # (d, strati L)
byte = 2                                   # bf16
H, W, c_s, p = 480, 832, 8, 2              # 480p, VAE 8x spaziale, patch 2x2
S = (H // (c_s * p)) * (W // (c_s * p))    # token per fotogramma latente
GiB, GB = 2**30, 10**9                     # binario e decimale

print("token per fotogramma latente:", S)
for nome, (d, L) in modelli.items():
    per_token = 2 * d * byte * L           # K e V, in tutti gli strati
    per_fotogramma = S * per_token
    print(f"{nome}: {per_token} B per token, "
          f"{per_fotogramma / GiB:.2f} GiB per fotogramma latente")
    for n in (3, 6, 21):
        print(f"  {n:2d} fotogrammi latenti: "
              f"{n * per_fotogramma / GiB:6.2f} GiB = "
              f"{n * per_fotogramma / GB:6.2f} GB")
```

```text
token per fotogramma latente: 1560
Wan 1.3B: 184320 B per token, 0.27 GiB per fotogramma latente
   3 fotogrammi latenti:   0.80 GiB =   0.86 GB
   6 fotogrammi latenti:   1.61 GiB =   1.73 GB
  21 fotogrammi latenti:   5.62 GiB =   6.04 GB
Wan 14B: 819200 B per token, 1.19 GiB per fotogramma latente
   3 fotogrammi latenti:   3.57 GiB =   3.83 GB
   6 fotogrammi latenti:   7.14 GiB =   7.67 GB
  21 fotogrammi latenti:  24.99 GiB =  26.84 GB
```

A 480p un fotogramma latente corrisponde a 1560 token. Per Wan 14B la cache di
un solo fotogramma latente occupa 1,19 GiB, e quella di 21 fotogrammi, cioè di
cinque secondi di video, ne occupa 24,99, pari a 26,84 GB se il gigabyte si
conta in miliardi di byte. Il blog di Krea riporta che con Wan 2.1 14B la
cache, durante l'addestramento, arriva a 25 GB per GPU, ma non indica la
risoluzione né se i suoi GB siano miliardi di byte o GiB. L'accordo fra i due
valori vale quindi soltanto come controllo sull'ordine di grandezza.

Krea Realtime 14B porta la generazione a blocchi con la cache su Wan 2.1 14B,
distillato con Self Forcing, e dichiara 11 fotogrammi al secondo con quattro
passi su una sola GPU B200, con circa un secondo di attesa per il primo
fotogramma {cite}`millon2025krea`. La fonte è il blog dell'azienda, senza
revisione né misure ripetute da terzi, e non dice a quale frequenza vada
riprodotto il video. Se la frequenza è quella del modello di partenza, 16
fotogrammi al secondo, anche Krea genera meno fotogrammi al secondo di quanti
ne servano per guardare il video.

Se la cache cresce senza limite, ogni fotogramma nuovo costa più del precedente
e la memoria occupata non ha un tetto. Self Forcing mette a confronto tre
strategie per la generazione lunga, e ne riporta il costo per ogni fotogramma
nuovo in ordine di grandezza, con $T$ passi di denoising e una finestra di $w$
fotogrammi latenti {cite}`huang2025self`. Un modello bidirezionale a finestra
scorrevole non può usare la cache, quindi a ogni passo ricalcola l'attenzione
sull'intera finestra, con un costo $O(T w^2)$. Un modello causale che usa la
cache, ma deve ricalcolarla ogni volta che la finestra si sposta, ha un costo
$O(w^2 + T w)$. La **cache che scorre** (*rolling KV cache*), infine, scarta il
fotogramma più vecchio e aggiunge il nuovo senza ricalcolare niente, con un
costo $O(T w)$. Gli autori la riprendono dalla finestra scorrevole dei modelli
linguistici, di cui StreamingLLM ha mostrato la fragilità quando scarta i primi
token del testo {cite}`xiao2024efficient`.

Le tre strategie si confrontano contando le coppie di fotogrammi che si
guardano, senza le costanti, per $T = 4$ e $w = 6$, che è la finestra di
Matrix-Game 2.0, un mondo interattivo a codice aperto. Al confronto si aggiunge
la cache che cresce senza limite:

```python
T, w = 4, 6          # passi di denoising, finestra in fotogrammi latenti
fps, c_t = 16, 4     # fotogrammi al secondo e compressione temporale di Wan
S, d, L, byte = 1560, 5120, 40, 2          # Wan 14B a 480p
GiB = 2**30
per_fotogramma = S * 2 * d * byte * L      # byte di cache per fotogramma

# costo di ogni nuovo fotogramma, in coppie di fotogrammi che si guardano
print("per nuovo fotogramma, con T = 4 e w = 6:")
print("  finestra bidirezionale, T w^2    :", T * w**2)
print("  causale con ricalcolo, w^2 + T w :", w**2 + T * w)
print("  cache che scorre, T w            :", T * w)

print()
print("durata  latenti  cache cresce  cache finestra  coppie cresce"
      "  coppie scorre")
for secondi in (5, 30, 60, 300):
    Fl = 1 + fps * secondi // c_t             # F' = 1 + (F - 1) / c_t
    cresce = sum(T * i for i in range(Fl))     # i guarda i precedenti
    scorre = sum(T * min(i, w) for i in range(Fl))
    print(f"{secondi:>4} s {Fl:>8} {Fl * per_fotogramma / GiB:>10.1f} GiB"
          f" {w * per_fotogramma / GiB:>10.2f} GiB {cresce:>14,} {scorre:>13,}")

print(f"\nuna finestra di {w} fotogrammi latenti copre {w * c_t / fps:.1f} s "
      "di video")
```

```text
per nuovo fotogramma, con T = 4 e w = 6:
  finestra bidirezionale, T w^2    : 144
  causale con ricalcolo, w^2 + T w : 60
  cache che scorre, T w            : 24

durata  latenti  cache cresce  cache finestra  coppie cresce  coppie scorre
   5 s       21       25.0 GiB       7.14 GiB            840           420
  30 s      121      144.0 GiB       7.14 GiB         29,040         2,820
  60 s      241      286.8 GiB       7.14 GiB        115,680         5,700
 300 s     1201     1429.4 GiB       7.14 GiB      2,882,400        28,740

una finestra di 6 fotogrammi latenti copre 1.5 s di video
```

Con la cache che scorre né il costo per fotogramma né la memoria dipendono
dalla durata del video: la memoria occupata è di 7,14 GiB sia per cinque
secondi sia per cinque minuti. Una cache che crescesse senza limite, per cinque
minuti di video, ne richiederebbe 1429, e le coppie di fotogrammi da
confrontare sarebbero quasi tre milioni invece di 28.740, cento volte
tante. La finestra ha però un limite, che riguarda ciò che il modello ricorda
del passato: sei fotogrammi latenti coprono un secondo e mezzo di video, e il
modello non guarda più direttamente ciò che ne è uscito.

La {numref}`fig-video-cache-che-scorre` mostra il processo in movimento, con
blocchi di tre fotogrammi latenti e una finestra larga due blocchi, cioè gli
stessi $w = 6$ fotogrammi del calcolo. I blocchi nascono da sinistra a destra
e ciascuno si ripulisce in quattro passi; la finestra della cache li segue, e a
ogni blocco nuovo scarta il più vecchio.

```{figure} ../figures/video-cache-che-scorre.svg
:name: fig-video-cache-che-scorre
:alt: Una fila di sette blocchi di fotogrammi latenti, tre fotogrammi per blocco. I blocchi nascono da sinistra a destra: ciascuno comincia come una texture fitta di rumore e in quattro passi diventa pulito. Una cornice, la finestra della cache, larga due blocchi, cioè sei fotogrammi latenti, segue il blocco che si sta generando; a ogni blocco nuovo lascia fuori il più vecchio, che resta visibile ma attenuato. Alla fine i blocchi sono tutti puliti, la finestra copre gli ultimi due e i primi cinque sono attenuati, fuori dalla finestra.
:width: 95%

Ogni blocco nasce dal rumore e si ripulisce in quattro passi; la finestra della
cache, larga due blocchi (sei fotogrammi latenti), lo segue e scarta il più
vecchio a ogni blocco nuovo.
```

Il lavoro sugli stessi fotogrammi si può anche organizzare in un altro modo,
detto **coda a rumore crescente**. Invece di terminare un blocco prima di
cominciare il successivo, il modello lavora su una fila di fotogrammi a livelli
di rumore diversi: il più vecchio è quasi pulito, il più nuovo è ancora quasi
tutto rumore. A ogni passo tutti i fotogrammi si ripuliscono un po’; quando il
primo è pulito esce dalla fila, e in fondo entra un nuovo fotogramma di solo
rumore. È il campionamento a zig-zag di Diffusion Forcing, con il futuro vicino
più pulito di quello lontano, usato per generare un flusso senza fine; è anche
lo schema adottato dallo Streamer di Wan e da MAGI-1
{cite}`wan2025wan,sandai2025magi`.

In un mondo interattivo, però, la coda ha uno svantaggio: quando si mostra il
fotogramma corrente, quelli che seguono sono già in parte generati, e un
comando arrivato in quel momento può influire su di loro solo in parte
{cite}`huang2025self`.

`````{tab} Elementare
Il taccuino si allunga a ogni pagina, di 1560 annotazioni per volta. Il
disegnatore lo tiene corto con una regola semplice: conserva
soltanto le annotazioni delle ultime sei pagine, e quando ne arriva una nuova
cancella quelle della più vecchia. In questo modo né il lavoro per ogni pagina
né lo spazio occupato dal taccuino crescono con la lunghezza del blocchetto.
Nel modello vero ogni pagina riassume quattro fotogrammi del video, quindi sei
pagine corrispondono a un secondo e mezzo, e [ciò che è uscito dal taccuino per
il disegnatore non esiste più]{.pt-matita}: un gatto che esce di scena per più
di un secondo e mezzo può rientrare diverso, o non rientrare affatto.

La prima pagina di ogni blocchetto è speciale: riassume un solo fotogramma
invece di quattro, e ha un tratto diverso dalle altre. Durante le lezioni il
disegnatore l'ha sempre trovata in cima al taccuino. Quando la prima pagina
esce dal taccuino, il disegnatore, che non l'ha mai visto senza quella pagina,
non lo riconosce più e si confonde: le immagini sfarfallano. Un primo rimedio è
l'esercizio: a lezione, nell'ultimo blocco di pagine, al disegnatore si
impedisce di guardare la prima pagina, così si abitua a farne a meno. Un altro
rimedio è conservare sempre la prima pagina, ma in questo caso il blocchetto
non può allontanarsi troppo da come è cominciato.

Un terzo rimedio richiede più fatica, ed è quello che adotta chi vuole un
blocchetto lungo e stabile. A ogni pagina nuova il disegnatore non si limita a
cancellare le annotazioni vecchie: rifà quelle delle pagine rimaste,
rileggendole pulite, perché erano state scritte quando nel taccuino c'erano
ancora pagine che ora non ci sono più, e ne conservavano le tracce. Ridisegna
poi la più vecchia delle pagine rimaste come una prima pagina, da un solo
fotogramma, con il tratto a cui è abituato.

Restano infine due scelte. La prima serve a evitare che il disegnatore ripeta
sempre lo stesso gesto, e per questo gli si suggerisce di dare meno peso alle
pagine vecchie. La seconda è la lunghezza del taccuino: meno pagine il
taccuino conserva, meno errori il disegnatore si trascina dietro, ma anche meno
movimenti complessi sa disegnare, perché non vede abbastanza indietro.
`````

`````{tab} Superiore
La cache ha una dimensione fissa, pari a $w\,S \cdot 2\,d\,L \cdot b$ byte, dove
$b$ è il numero di byte per elemento; per Wan 14B a 480p con $w = 6$ vale 7,14
GiB. Il costo di un fotogramma nuovo è $O(T w)$, quello della cache che scorre
di Self Forcing. Il limite è che la memoria diretta del modello coincide con la
finestra stessa, che contiene $w\,c_t$ fotogrammi di video: quelli scartati
sopravvivono soltanto come tracce nelle chiavi e nei valori degli strati
profondi. A 16 fotogrammi al secondo e con $c_t = 4$, sei fotogrammi latenti
corrispondono a 24 fotogrammi, cioè a 1,5 secondi (21 fotogrammi finché la
finestra contiene il primo latente, che ne vale uno solo).

Il fattore $2\,d$ per strato vale per Wan, dove ogni testa di query ha chiavi e
valori propri. La tabella del modello assegna 12 teste alla versione da 1,3
miliardi e 40 a quella da 14, e il codice pubblicato proietta chiavi e valori
sull'intera larghezza $d$, senza le condivisioni di GQA e MQA descritte nella
{doc}`sezione sull'attenzione in pratica </Transformers/attenzione-in-pratica>`.
Il testo, che entra attraverso la cross-attention, contribuisce con un termine
che non dipende dalla durata, e per questo non si conta.

Il primo fotogramma latente ha statistiche diverse dagli altri, perché è
l'unico che codifica una sola immagine, senza compressione temporale (è
l'effetto della convoluzione causale del {doc}`VAE video
</GenerazioneVideo/comprimere-il-tempo>`). In addestramento il modello lo ha
sempre visto in cima alla finestra; quando il primo fotogramma esce dalla
finestra, la distribuzione dell'ingresso cambia e si produce uno sfarfallio.
Self Forcing risolve il problema in addestramento, limitando l'attenzione in
modo che l'ultimo blocco non veda il primo, cioè simulando la condizione della
generazione lunga {cite}`huang2025self`. L'alternativa più immediata è non
scartare mai il primo fotogramma, così come StreamingLLM non scarta mai i primi
token di un testo {cite}`xiao2024efficient`. Krea prova questa soluzione e
riferisce che riduce gli artefatti, ma che limita quanto il video può
allontanarsi dal suo inizio {cite}`millon2025krea`.

Krea individua nella cache anche una seconda fonte di accumulo. Le chiavi e i
valori dei fotogrammi nella finestra hanno un campo ricettivo maggiore di $w$,
perché sono stati calcolati quando i fotogrammi già scartati erano ancora
visibili, e ne propagano l'informazione negli strati profondi. Il rimedio è
ricalcolare la cache a ogni scarto, passando alla rete i soli fotogrammi puliti
della finestra con la maschera causale a blocchi. Il primo fotogramma RGB della
finestra, inoltre, si ricodifica come latente a fotogramma singolo, e torna
così a essere un'immagine come in addestramento. Con $S$ token per fotogramma,
il costo di ogni scarto passa da $O(S^2 w)$, quanto richiede la sola scrittura
nella cache del fotogramma nuovo, a $O\big(S^2\,w(w+1)/2\big)$, quanto richiede
il ricalcolo dell'intera finestra. È il termine in $w^2$ della strategia con
ricalcolo, che Self Forcing scarta perché su video di 10 secondi scende a 4,6
fotogrammi al secondo, contro i 16,1 della cache che scorre
{cite}`huang2025self`.

Krea accetta questo costo e accorcia la finestra a tre fotogrammi latenti (12
fotogrammi RGB, o 9 con la ricodifica): è un compromesso fra coerenza e
velocità, scelto perché l'attenzione è la principale fonte di latenza. Aggiunge
poi un bias negativo sui punteggi d'attenzione verso i fotogrammi passati, che
riduce l'accumulo d'errore e il moto ripetitivo. Una finestra più corta riduce
l'accumulo, ma limita il movimento complesso, perché il modello non vede
abbastanza indietro {cite}`millon2025krea`.

Fra i modelli che usano la coda a rumore crescente, lo Streamer di Wan si
addestra su sequenze lunghe il doppio della finestra, la cui prima metà serve
soltanto da riscaldamento, e per la continuità fa rientrare i fotogrammi usciti
con livello di rumore zero {cite}`wan2025wan`. MAGI-1 applica la coda a blocchi
di 24 fotogrammi, pari a un secondo a 24 fotogrammi al secondo. Un blocco
comincia quando il precedente ha raggiunto un certo livello di pulizia, con al
più quattro blocchi elaborati in parallelo e un costo di picco costante; il
rumore che cresce lungo i blocchi è usato anche in addestramento
{cite}`sandai2025magi`.
`````

## Dal video al mondo: i comandi come condizione

Un **mondo interattivo** è un video autoregressivo in cui ogni fotogramma
riceve una condizione in più, il comando di chi gioca. Ogni fotogramma dipende
quindi dai fotogrammi precedenti e dai comandi dati fino a quel momento, e la
fattorizzazione diventa

$$
p\big(\mathbf{x}^{1:F'} \mid \mathbf{a}^{1:F'}\big) = \prod_{i=1}^{F'}
p\big(\mathbf{x}^{i} \mid \mathbf{x}^{<i},\, \mathbf{a}^{\le i}\big),
$$

dove $\mathbf{a}^i$ è il comando, il vettore dei tasti premuti e del movimento
del mouse, dato prima di vedere il fotogramma $i$. Il prodotto è una scelta
di modellazione: descrive la distribuzione dei fotogrammi quando i comandi
sono imposti. Sui dati registrati, invece, chi gioca sceglie il comando dopo
aver visto lo schermo, e il condizionamento ordinario non si fattorizza in
questo modo. Genie ricava i comandi dal video senza etichette, mentre GameNGen
usa quelli registrati insieme alle partite; il modello di azioni latenti di
Genie è descritto nella {doc}`sezione sui mondi da giocare
</WorldModels/simulatori-e-dibattito>`. Un esempio aperto, con i pesi e il
codice pubblici, è Matrix-Game 2.0 {cite}`he2025matrix`.

`````{tab} Elementare
Prima di ogni blocco di pagine il disegnatore riceve dal giocatore un
bigliettino per ogni pagina, con i tasti premuti (sinistra, avanti, la
direzione dello sguardo), e appoggia i bigliettini accanto alle pagine da
disegnare. Ogni pagina mostra l'effetto dei bigliettini del proprio blocco e di
quelli arrivati prima, mai di quelli dei blocchi futuri, perché il disegnatore
guarda soltanto il passato; per la stessa ragione un bigliettino non cambia le
pagine già finite. È il gioco a imporre il ritmo: il disegnatore deve finire le
pagine almeno alla velocità con cui il giocatore le sfoglia. Per imparare, il
disegnatore ha sfogliato una grande raccolta di blocchetti, ciascuno
accompagnato dai bigliettini con i comandi dati mentre quelle pagine venivano
registrate.

Da qui seguono due conseguenze. La prima riguarda il ritardo: le pagine di un
blocco si disegnano insieme sul tavolo, quindi un tasto premuto mentre il
blocco è in lavorazione ha effetto solo dal blocco successivo, e fra il tasto e
la pagina che ne mostra l'effetto passa almeno il tempo necessario a disegnare
un blocco intero. La seconda riguarda la memoria, perché il taccuino è corto:
se dopo pochi secondi il giocatore torna nel punto da cui è partito, il
disegnatore non ha più quella parte del mondo nel taccuino e deve ridisegnarla,
con il rischio che venga diversa dall'originale. A queste due si aggiunge il
difetto di ogni blocchetto: le pieghe si sommano.
`````

`````{tab} Superiore
In Matrix-Game 2.0 {cite}`he2025matrix` un modulo d'azione, aggiunto in ogni
strato del DiT (1,8 miliardi di parametri in tutto), inietta i comandi di
tastiera e mouse fotogramma per fotogramma: il movimento del mouse viene
concatenato al latente, mentre i tasti entrano attraverso una cross-attention.
Il modello principale è addestrato su circa 800 ore di video a 360p annotati
con le azioni, provenienti da Minecraft e da scene prodotte con Unreal Engine,
più 85 ore di video reali; altre due raccolte di dati, tratte da due
videogiochi, servono a provare il metodo su scene diverse.

La distillazione segue la procedura di Self Forcing: prima un'inizializzazione
su circa 40.000 coppie ottenute dalla ODE del maestro, poi Self Forcing con
DMD, con blocchi di tre fotogrammi latenti e una finestra locale di sei. Con
una finestra di nove gli artefatti compaiono prima. Il modello raggiunge 25
fotogrammi al secondo su una singola H100 riducendo i passi da quattro a tre e
mantenendo i moduli d'azione soltanto nella prima metà degli strati.

È la causalità a rendere possibile questo condizionamento. Con l'attenzione
bidirezionale ogni fotogramma dipenderebbe anche dai comandi futuri, che al
momento di mostrarlo non sono ancora arrivati. Con la maschera a blocchi,
invece, la fattorizzazione vale blocco per blocco, se $\mathbf{x}^i$ indica il
blocco $i$ e $\mathbf{a}^i$ i comandi dei suoi fotogrammi. Un comando raggiunge
allora il proprio blocco e i successivi, mai i precedenti. Poiché dentro un
blocco l'attenzione è bidirezionale, i comandi di tutti i suoi fotogrammi
devono essere noti prima di ripulirlo. Ne segue che un comando arrivato
durante la generazione di un blocco agisce soltanto dal blocco successivo, e
che la reattività è limitata dalla durata del blocco. Restano infine i due
limiti della cache che scorre: la finestra di $w$ fotogrammi è l'unica memoria
diretta del modello, e l'errore si accumula.
`````

Genie 3, un sistema chiuso, affronta lo stesso problema, e il blog che lo
presenta ne parla con parole proprie {cite}`parkerholder2025genie3`. Il sistema
genera mondi che si possono attraversare in tempo reale, a 24 fotogrammi al
secondo e a 720p, coerenti per qualche minuto e con una memoria visiva che
arriva fino a un minuto prima. Le difficoltà dichiarate corrispondono a quelle
della cache e dell'accumulo d'errore. A ogni fotogramma il modello deve tener
conto della traiettoria generata fino a quel momento, che cresce con il tempo,
e deve farlo più volte al secondo, in risposta ai comandi appena arrivati. Il
blog osserva poi che generare un ambiente in modo autoregressivo è in generale
più difficile che generare un video intero, perché le imprecisioni si
accumulano. La coerenza è presentata come una capacità emergente, non come
l'effetto di una rappresentazione tridimensionale esplicita.

Il blog non dichiara l'architettura, il numero di parametri, il tipo di
latente, se il modello usi la diffusione, come sia fatta la memoria, su quale
hardware giri né con quali dati sia stato addestrato. Il calcolo della cache
può offrire soltanto un termine di paragone: una memoria di un minuto,
conservata come finestra di cache, occuperebbe 286,8 GiB per Wan 14B a 480p,
una risoluzione più bassa di quella di Genie 3. Questo valore è il costo del
meccanismo della cache, e non dice niente su come Genie 3 ottenga la propria
memoria.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un generatore che ripulisce tutto il clip insieme non mostra niente finché
  non ha finito. Perché ci si possa giocare dentro, il disegnatore deve invece
  procedere per blocchi di poche pagine, guardando solo quelle già finite e
  tenendo un taccuino per non rileggere tutto. Il pubblico vede un blocco solo
  quando è pulito, e a parità di allenamento i blocchetti vengono un po’
  peggio.
- A lezione il disegnatore ha visto solo passati perfetti, mentre in scena
  continua dalle proprie pagine, con le loro sbavature: è l'exposure bias.
  L'insegnante può sporcare le pagine vere con macchie diverse (Diffusion
  Forcing), oppure far esercitare il disegnatore sul proprio blocchetto e farlo
  giudicare per intero, confrontandolo con quelli di un maestro lento e bravo
  (Self Forcing). Nessuno dei due rimedi fa sparire la piega per sempre.
- Un allievo che dà quattro ripassate impara da un maestro che ne dà
  cinquanta: lo si giudica sull'insieme dei blocchetti, e poiché tende a
  restare nei generi che gli riescono, varia meno del maestro.
- Il taccuino conserva solo le ultime pagine, e ciò che ne esce non esiste più:
  sei pagine di blocchetto corrispondono a un secondo e mezzo di video. La prima
  pagina, che riassume un solo fotogramma, ha un tratto diverso e, quando esce,
  fa sfarfallare il blocchetto. Rifare le annotazioni a ogni pagina nuova
  richiede più fatica, ma cancella le tracce delle pagine uscite dal taccuino.
- In un mondo da giocare i bigliettini del giocatore arrivano prima di ogni
  blocco, e hanno effetto solo da quel blocco in poi. Genie 3, un sistema
  chiuso, dichiara di ricordare fino a un minuto prima, ma non dice come ci
  riesca.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La fattorizzazione
  $p(\mathbf{x}^{1:F'}) = \prod_i p(\mathbf{x}^i \mid \mathbf{x}^{<i})$,
  insieme alla maschera causale a blocchi (bidirezionale dentro un blocco di
  $k$ fotogrammi latenti) e alla KV cache scritta con una passata a $t = 0$
  sul blocco pulito, permette di mostrare i fotogrammi mentre si generano.
  Nessun pixel esce prima che il primo blocco sia finito (in CausVid lo impone
  anche il VAE), e il modello causale rende meno di quello bidirezionale.
- Exposure bias: il teacher forcing ottimizza una perdita per fotogramma su un
  passato vero. Diffusion Forcing assegna a ogni fotogramma un livello $t_i$
  indipendente, e ogni termine del TF corrisponde a una delle sue sequenze di
  livelli ($t_j = 0$ per $j < i$). Self Forcing addestra sul rollout con la
  cache e con gradiente troncato, usando una perdita fra distribuzioni sul
  video intero (DMD, SiD, GAN) rispetto a un maestro bidirezionale, senza video
  registrati; oltre la durata di addestramento non ha un bersaglio, e
  l'accumulo resta.
- La distillazione di CausVid è asimmetrica (maestro bidirezionale, studente
  causale a $T = 4$), e con la DMD perde in diversità, perché la KL inversa è
  *mode-seeking*.
- Il costo di ogni fotogramma nuovo, con $T$ passi e finestra $w$, è
  $O(T w^2)$ per la finestra bidirezionale, $O(w^2 + T w)$ per la cache con
  ricalcolo e $O(T w)$ per la cache che scorre. La cache occupa
  $w\,S \cdot 2\,d\,L \cdot b$ byte (7,14 GiB per Wan 14B a 480p con $w = 6$),
  e la memoria diretta del modello coincide con la finestra: 1,5 secondi a 16
  fotogrammi al secondo.
- Il primo fotogramma latente ha statistiche diverse dagli altri: Self Forcing
  lo nasconde all'ultimo blocco durante l'addestramento, mentre Krea a ogni
  scarto ricalcola la cache e ricodifica il primo fotogramma, con un costo
  $O(S^2 w(w+1)/2)$.
- Un mondo interattivo condiziona ogni fotogramma, oltre che al passato, ai
  comandi $\mathbf{a}^{\le i}$. Con la maschera a blocchi un comando raggiunge
  solo il proprio blocco e i successivi, e la durata del blocco limita la
  reattività. Genie 3 dichiara una memoria visiva fino a un minuto, ma non dice
  come la ottenga.
```
`````

Un mondo generato in questo modo è fatto di immagini e di comandi. Il suono
segue un orologio proprio, e mantenerlo allineato a quello dei fotogrammi è il
problema affrontato nella sezione sul {doc}`suono delle immagini
</GenerazioneVideo/il-suono-delle-immagini>`.

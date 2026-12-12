---
titolo_ricerca: "Gate e delta rule: scrivere meglio nella memoria"
descrizione: "Come far dimenticare e correggere la memoria dell'attenzione
  lineare: i gate, la delta rule, Gated DeltaNet e la lettura come regressione
  online."
---
# Scrivere meglio nella memoria: gate e delta rule

L'attenzione lineare causale è una rete ricorrente. Al posto della KV cache,
che cresce a ogni token, conserva un'unica memoria $\mathbf{S}_t$ di dimensione
fissa. Ogni token vi scrive un'associazione chiave → valore, che si somma a
quelle già presenti; per leggere la memoria basta moltiplicare $\mathbf{S}_t$
per la query, invece di scorrere tutto il contesto.

`````{tab} Elementare

Il registro della sala si consulta come una rubrica: cerchi la voce di
un'etichetta e leggi l'informazione che le corrisponde. È però una rubrica
particolare. Non ha una riga per ogni contatto, ma un numero fisso di caselle,
e ogni voce nuova si somma a ciò che è già scritto. Per questo, quando le
chiedi «che cosa corrisponde a questa etichetta?», la rubrica non ti
restituisce una riga sola: ti risponde con un miscuglio, in cui pesa
soprattutto l'informazione scritta sotto l'etichetta più somigliante, più un
po’ di tutte le altre. Finché le etichette sono ben diverse fra loro, quel
«po’ di tutte le altre» è trascurabile, e la rubrica funziona.

`````

`````{tab} Superiore

Consideriamo la notazione semplificata delle architetture moderne, nella quale
la feature map è assorbita nelle proiezioni che producono $\mathbf{k}_t$ e
$\mathbf{q}_t$ e il normalizzatore $\mathbf{z}_t$ non compare. Fra queste
architetture, GLA non usa alcuna feature map, mentre DeltaNet inserisce nelle
proiezioni una SiLU seguita dalla normalizzazione $L_2$. In questa notazione la
memoria si aggiorna secondo la ricorrenza

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t\, \mathbf{k}_t^\top ,
$$

e si legge applicando lo stato alla query, $\mathbf{o}_t = \mathbf{S}_t\,
\mathbf{q}_t$. Qui $\mathbf{k}_t$, $\mathbf{v}_t$ e $\mathbf{q}_t$ sono le
chiavi, i valori e le query già incontrati nell'attenzione dei Transformer, e
il prodotto esterno $\mathbf{v}_t \mathbf{k}_t^\top$ scrive il valore sotto la
sua chiave. La matrice $\mathbf{S}_t \in \mathbb{R}^{d_v\times d_k}$ è la
memoria dopo la lettura dei primi $t$ token: le righe sono indicizzate dal
valore, le colonne dalla chiave.

`````

La scrittura che si limita a sommare, l'accumulo puro, ha due difetti: non
dimentica e non corregge. A ciascun difetto corrisponde un rimedio: il *gate*
fa decadere le voci già scritte; la *delta rule* scrive soltanto la differenza
fra il valore giusto e quello che la memoria restituisce già. Su questi due
meccanismi, e sulle loro combinazioni, si costruiscono le **ricorrenze
lineari**, cioè le memorie di dimensione fissa riscritte a ogni token: una
famiglia che comprende sia l'attenzione lineare sia gli {doc}`State Space
Model </StateSpaceModel/overview>`.

## Dimenticare: i gate

Il primo rimedio è far decadere le voci vecchie. Invece di passare la memoria
intatta al passo successivo, la si moltiplica a ogni passo per un fattore di
decadimento minore di uno, così che una voce scritta molti passi prima pesi
sempre meno, fino a svanire. Questo fattore è il **cancello di dimenticanza**
(*forget gate*), lo stesso che nelle LSTM dei
{doc}`modelli di sequenza </NaturalLanguageProcessing/modelli-sequenza>`
decideva quali informazioni lasciar andare. Lo aggiunsero alle LSTM Gers,
Schmidhuber e Cummins, nel 2000 {cite}`gers2000learning`. Qui il gate compare
nella sua forma più semplice: un numero fra zero e uno che moltiplica la
memoria.

`````{tab} Elementare

Ora il registro è una lavagna, e il gesso sbiadisce da solo. A ogni passo tutte
le voci si affievoliscono un po’: quelle appena scritte restano nitide, quelle
vecchie diventano quasi invisibili. Se il fattore di sbiadimento è $0{,}9$,
dopo dieci passi una voce vale $0{,}9^{10} \approx 0{,}35$ di quanto valeva
all'inizio, cioè circa un terzo. Così la lavagna non si satura mai, perché fa
spazio scartando ciò che è stato scritto molto tempo prima.

Nessuno sceglie a mano, parola per parola, quel numero (lo $0{,}9$). I modi di
stabilirlo sono tre, dal più grossolano al più selettivo, e ogni modello di
questa famiglia ne adotta uno. Nel primo chi progetta il modello fissa il
fattore una volta per tutte, e il fattore non cambia più: è la scelta di
RetNet, che si incontra con le {doc}`architetture
lineari </AttenzioneLineare/architetture-lineari>`. Nel secondo è il modello a
calcolarlo, parola per parola, a partire dalla parola che sta leggendo: davanti
a una parola importante la lavagna sbiadisce poco, davanti a un intercalare
come «cioè» o «insomma» sbiadisce molto. È la scelta di Mamba-2, un modello
della famiglia degli {doc}`State Space Model </StateSpaceModel/overview>`. In
questo secondo caso non c'è un valore da conservare, perché ciò che il modello
ha appreso durante l'addestramento è il *modo* di ricalcolare il fattore a ogni
parola.

Il terzo modo è il più fine. Sbiadire *tutta la lavagna allo stesso ritmo* è
una scelta grossolana, perché in una parte può esserci un dettaglio che servirà
ancora fra mille parole, e in un'altra soltanto appunti da usare una volta
sola. Sarebbe meglio far sbiadire ogni zona al suo ritmo: tenere nitida la zona
con le cose che contano (fattore $0{,}99$, quasi non svanisce) e cancellare in
fretta quella degli appunti di servizio (fattore $0{,}5$, dimezza a ogni
passo). È la differenza fra abbassare le luci di tutta la stanza e regolare
ogni lampada per conto suo.

Le zone, inoltre, non sono scelte a caso. Dentro il modello l'etichetta di una
voce è una fila di numeri, e le posizioni di quella fila si chiamano
**canali**. La lavagna è divisa in colonne, una per canale, e le zone sono
queste colonne. Ogni voce nuova si distribuisce su tutte le colonne, e ogni
colonna ha un suo fattore di sbiadimento, un suo cancello, che agisce soltanto
su quella colonna.

Anche in questo caso nessuno sceglie i fattori a mano: il modello li ricalcola
a ogni parola, come faceva con il fattore unico valido per tutta la lavagna, ma
adesso ne ricalcola una fila intera invece di uno solo. Il modello che procede
così si chiama **GLA**, cioè attenzione lineare con i cancelli (in inglese
*gated linear attention*).

`````

`````{tab} Superiore

La forma più semplice di gate è il **decadimento scalare**, nel quale un unico
numero $\alpha_t \in (0,1)$ moltiplica l'intera memoria,

$$
\mathbf{S}_t = \alpha_t\, \mathbf{S}_{t-1} + \mathbf{v}_t\, \mathbf{k}_t^\top ,
$$

dove $\alpha_t$ è il cancello di dimenticanza al passo $t$ e $\mathbf{v}_t
\mathbf{k}_t^\top$ è la nuova voce scritta. È la ricorrenza di RetNet
{cite}`sun2023retnet`, nella quale $\alpha_t = \gamma$ è una costante fissata a
priori (data-*indipendente*) e diversa per ciascuna testa, così da coprire
orizzonti temporali diversi. È anche la ricorrenza di **Mamba-2**
{cite}`dao2024mamba2`, nella quale invece $\alpha_t$ è prodotto dall'input, ed è
quindi data-*dipendente*. Mamba-2 è un modello a spazio degli stati, presentato
nel {doc}`capitolo sugli
State Space Model </StateSpaceModel/overview>`.

Sviluppando la ricorrenza si vede l'effetto del gate: il contributo scritto al
passo $j$ arriva al passo $t$ moltiplicato per $\prod_{i=j+1}^{t}\alpha_i$, cioè
decade in modo (quasi) esponenziale con la distanza.

Un gate scalare, però, applica la stessa dimenticanza a *tutte* le dimensioni
della memoria. La Gated Linear Attention (GLA) di Yang e colleghi, presentata
all'ICML 2024 {cite}`yang2024gla`, rende la dimenticanza molto più fine
sostituendo lo scalare con un **gate diagonale**:

$$
\mathbf{S}_t = \mathbf{S}_{t-1}\, \operatorname{Diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t\, \mathbf{k}_t^\top ,
$$

dove ora $\boldsymbol{\alpha}_t \in (0,1)^d$ è un *vettore* di gate, uno per
ciascun canale della chiave, e $\operatorname{Diag}(\boldsymbol{\alpha}_t)$ è
la matrice diagonale che ha per elementi le sue componenti. Il grassetto
distingue il vettore dallo scalare $\alpha_t$ della formula precedente: il
ruolo è lo stesso, ma le componenti sono $d$ anziché una.

Si noti che il lato da cui la matrice diagonale moltiplica lo stato cambia il
risultato. Con la convenzione $\mathbf{S} = \sum_i \mathbf{v}_i
\mathbf{k}_i^\top$ e la lettura $\mathbf{o} = \mathbf{S}\mathbf{q}$, le colonne
di $\mathbf{S}$ sono indicizzate dai canali della chiave e le righe da quelli
del valore. Moltiplicando da destra, quindi, ogni colonna decade al proprio
ritmo, ed è ciò che si vuole; moltiplicando da sinistra decadrebbero i canali
del valore, che è un'altra cosa. Per la stessa ragione anche la transizione
della delta rule moltiplica lo stato da destra. Con questa convenzione,
$\alpha_{t,i}\to 1$ conserva il canale $i$ (al limite si torna
all'accumulo puro), mentre $\alpha_{t,i}\to 0$ lo azzera.

Il vettore dei gate si ricava dall'input con una proiezione a **basso rango**,
cioè attraverso un collo di bottiglia di dimensione 16, seguita da una
sigmoide: in questo modo si ottengono $d$ gate distinti contenendo il numero di
parametri. Gli autori elevano poi la sigmoide a $1/\tau$, con $\tau = 16$, un
parametro che chiamano *temperatura* e che spinge i gate verso 1 rallentando
l'oblio. In formule, $\boldsymbol{\alpha}_t =
\sigma\big(\mathbf{W}^2_\alpha \mathbf{W}^1_\alpha \mathbf{x}_t +
\mathbf{b}_\alpha\big)^{1/\tau}$, dove $\mathbf{W}^1_\alpha$ porta
l'ingresso $\mathbf{x}_t$ da $d_{\text{model}}$ a 16 dimensioni, e
$\mathbf{W}^2_\alpha$ lo porta da 16 alla dimensione $d$ delle chiavi. In GLA
le chiavi hanno, in tutto, metà della dimensione del modello.

I tre gate formano una gerarchia, dal più grossolano al più selettivo:
scalare fisso (RetNet) $\to$ scalare data-dipendente (Mamba-2) $\to$ diagonale
data-dipendente (GLA).

`````

[Il gate attenua il primo difetto, la saturazione, ma dimentica anche ciò che
servirebbe]{.pt-matita}. Ad esempio, nei test in cui bisogna ritrovare un dato
nascosto in un testo lungo, Mamba-2, che decade troppo in fretta, peggiora
molto oltre i 2000 token {cite}`yang2024gateddelta`. Sul secondo difetto il
gate non agisce: per quanto le voci decadano, ogni scrittura resta
un'aggiunta cieca, e nessun meccanismo controlla se la voce nuova contraddice
quelle già presenti.

## Correggere: la delta rule

Il secondo rimedio consiste nel guardare che cosa c'è già scritto, prima di
scrivere. L'idea ha radici lontane, e le ha riportate alla luce una scoperta
del 2021 sulla regola con cui la memoria si riscrive.

In quell'anno Schlag, Irie e Schmidhuber si accorgono che l'attenzione lineare,
che negli articoli si chiama anche *Transformer lineare*, coincide a tutti gli
effetti con una rete progettata da Schmidhuber negli anni Novanta: il **fast
weight programmer**, cioè il «programmatore di pesi veloci»
{cite}`schlag2021linear`.

Il nome indica che in queste reti convivono due memorie con due velocità
diverse. I **pesi lenti** sono i parametri della rete: la rete li apprende
durante l'addestramento, e restano fissi mentre il modello si usa. I **pesi
veloci** sono la matrice $\mathbf{S}_t$, che cambia a ogni token. In altri
termini, i pesi lenti non contengono le risposte, ma le istruzioni con cui la
rete, mentre legge, riscrive la memoria veloce.

Se la rete riscrive la propria memoria, la regola con cui la riscrive è una
scelta di progetto. L'attenzione lineare si limita a sommare prodotti esterni,
secondo quella che nelle memorie associative si chiama *regola di covarianza*;
la delta rule, prima di scrivere, guarda che cosa la memoria contiene già.

`````{tab} Elementare

Devi annotare nella rubrica una cifra nuova, e puoi farlo in due modi. Il primo
è sommarla alla voce senza nemmeno guardare che cosa c'è scritto. Se lì c'era
già una cifra, magari sbagliata, le due si sommano, e chi consulta
la rubrica riceve come risposta un miscuglio in cui non riconosce più né la
cifra vecchia né quella nuova.

Il secondo modo è cercare prima la voce e leggere che cosa c'è scritto. Alla
voce «Mario» oggi la rubrica risponde che Mario ti deve $7$ euro,
mentre la cifra giusta è $10$. La differenza è $10 - 7 = 3$, e annoti soltanto
quella.

La *dose* è un numero fra zero e uno che stabilisce quanta parte della
differenza annotare; nelle formule si chiama *beta* e si scrive $\beta$. A metà
dose scrivi $0{,}5 \times 3 = 1{,}5$, e da quel momento alla voce «Mario» la
rubrica risponde $8{,}5$: una cifra più vicina alla verità, ottenuta senza
cancellare niente di colpo. A dose piena, con $\beta = 1$, la cifra vecchia
sparisce e resta il $10$; a dose zero resta il $7$. Questo modo di scrivere,
che annota soltanto la differenza, si chiama **delta rule**: è ciò che fa chi
corregge un tiro spostandosi di quanto ha sbagliato, invece di ripartire da
capo.

La stessa correzione si può eseguire in un altro modo, e il risultato è
identico. Invece di annotare la differenza, cancelli metà del $7$ e scrivi al
suo posto metà del $10$: resta $3{,}5 + 5 = 8{,}5$, lo stesso valore di prima.
La dose è una sola, e stabilisce insieme quanto cancellare e quanto riscrivere.
Per questo a dose zero la voce resta com'era: ciò che si scrive *è* la
correzione, e senza correzione non si cancella niente e non si scrive niente.

La dose piena, però, fa sparire la cifra vecchia solo se tutte le etichette
sono scritte con la stessa forza. Se «Mario» fosse scritto col pennarello, e
pesasse quindi il doppio, la dose piena correggerebbe il doppio dell'errore. Dal
$7$ arriveresti a $13$, sbagliando di $3$ dall'altra parte, e al passo
successivo torneresti a $7$: avanti e indietro per sempre, senza fermarti mai
sul $10$, come il tiratore che esagera ogni correzione e manda ogni colpo
dall'altra parte del bersaglio. Per questo chi tiene una rubrica di questo tipo
riporta prima tutte le etichette alla stessa misura.

Come per il fattore di sbiadimento, è il modello a calcolare la dose, a ogni
parola e in base alla parola che sta leggendo; ciò che ha appreso durante
l'addestramento è il modo di ricalcolarla. Correggere in proporzione all'errore
è un'idea antica dell'ingegneria: la espressero in formula Widrow e Hoff nel
1960, per una macchina che imparava correggendo i propri errori.

`````

`````{tab} Superiore

Al passo $t$, prima di scrivere, si interroga la memoria con la *chiave*
corrente e si ottiene il valore che la memoria già predice per quella chiave,

$$
\bar{\mathbf{v}}_t = \mathbf{S}_{t-1}\, \mathbf{k}_t .
$$

Qui $\bar{\mathbf{v}}_t$ è la «vecchia risposta», cioè ciò che la memoria
restituisce alla chiave $\mathbf{k}_t$ prima dell'aggiornamento. La delta rule
scrive soltanto l’errore $\mathbf{v}_t - \bar{\mathbf{v}}_t$, moltiplicato per
un *learning rate* $\beta_t \in (0,1)$ che la rete calcola a ogni passo. Il
learning rate vale $\beta_t =
\sigma(\mathbf{w}_\beta^\top \mathbf{x}_t)$, dove $\mathbf{x}_t$ è il vettore
in ingresso al passo $t$, $\mathbf{w}_\beta$ un vettore di pesi appresi e
$\sigma$ la sigmoide, che tiene $\beta_t$ fra $0$ e $1$. L'aggiornamento della
memoria è

$$
\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t\,(\mathbf{v}_t - \bar{\mathbf{v}}_t)\, \mathbf{k}_t^\top
    = \mathbf{S}_{t-1} + \beta_t\,(\mathbf{v}_t - \mathbf{S}_{t-1} \mathbf{k}_t)\, \mathbf{k}_t^\top .
$$

È la regola di **Widrow–Hoff** (o LMS) {cite}`widrow1960adaptive`, che sta alla
base dell'apprendimento adattivo. Raccogliendo i termini che contengono lo
stato precedente si ottiene la forma di **Householder generalizzata**, che
mette in evidenza la transizione di stato:

$$
\mathbf{S}_t = \mathbf{S}_{t-1}\,(\mathbf{I} - \beta_t\, \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t\, \mathbf{v}_t\, \mathbf{k}_t^\top ,
$$

dove $\mathbf{I}$ è l'identità e $\mathbf{k}_t \mathbf{k}_t^\top$ è il prodotto
esterno della chiave con se stessa. Il fattore $(\mathbf{I} - \beta_t
\mathbf{k}_t \mathbf{k}_t^\top)$ agisce come una transizione di stato: cancella
la vecchia traccia lungo la direzione $\mathbf{k}_t$ appena prima che vi si
scriva quella nuova. Per $\beta_t \to 1$ e chiave di norma unitaria la voce di
$\mathbf{k}_t$ viene sovrascritta del tutto ($\mathbf{S}_t\mathbf{k}_t =
\mathbf{v}_t$), mentre per $\beta_t \to 0$ la memoria resta intatta. I due
estremi sono limiti, perché la sigmoide non li raggiunge.

Gli autovalori del fattore valgono tutti $1$ tranne uno, che vale
$1 - \beta_t \lVert \mathbf{k}_t \rVert^2$. Perché cadano tutti in $[0,1]$
basta che $\beta_t \lVert \mathbf{k}_t \rVert^2
\le 1$, e per garantirlo si normalizzano le chiavi: in norma $L_1$ nel modello
di Schlag e colleghi, in norma $L_2$ in DeltaNet {cite}`yang2024deltanet`, dove
con $\beta_t = 1$ il fattore diventa un proiettore. La norma spettrale del
fattore, però, vale $1$, e quindi il fattore non è una contrazione: restringe
una sola direzione e lascia intatte le altre.

Già Schlag e colleghi abbandonano il normalizzatore $\mathbf{z}_t$, e in sua
assenza GLA e DeltaNet stabilizzano la lettura con una normalizzazione
sull'uscita: una LayerNorm in GLA, una RMSNorm in DeltaNet. Per tenere
limitato lo stato, i due modelli seguono due strade diverse. In DeltaNet è
la normalizzazione delle chiavi a tenere gli autovalori della transizione
dentro $[0,1]$; in GLA le chiavi sono una semplice proiezione lineare, e a
tenere limitato lo stato è il gate $\boldsymbol{\alpha}_t \in (0,1)^d$, che fa
decadere la memoria a ogni passo.

`````

Resta un problema pratico: il gate si può calcolare in anticipo, la correzione
no. Poiché $\alpha_t$ dipende soltanto dall'ingresso, i prodotti
$\prod_i \alpha_i$, che dicono quanto resterà fra dieci token di ciò che si
scrive adesso, si calcolano per tutti i passi insieme, distribuendo il lavoro
su molte unità di calcolo. La correzione
$\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t$, invece, dipende dallo stato
precedente. Per sapere che cosa scrivere al token numero cento bisogna prima
leggere che cosa la memoria risponde alla sua chiave, e la risposta dipende da
tutte le novantanove correzioni precedenti. In questa forma la
ricorrenza obbliga a completare ogni passo prima di calcolare il successivo.

Per questa ragione il modello con la delta rule è nato lento. Lo propongono
nel 2021 gli stessi Schlag, Irie e Schmidhuber, che lo addestrano
come modello linguistico e lo chiamano **Delta Network**; la letteratura
successiva scriverà il nome tutto attaccato, *DeltaNet*. Il loro algoritmo
procede un token dopo l'altro: sfrutta male l'hardware parallelo, e non
si riesce a usarlo oltre i modelli di piccole dimensioni. Nel 2024, alla
conferenza NeurIPS, Yang e colleghi superano l'ostacolo con un algoritmo
**chunk-parallel**, che divide la sequenza in blocchi e dentro ogni blocco
calcola tutto insieme {cite}`yang2024deltanet`.

Il nuovo algoritmo si fonda su un'osservazione: per calcolare le correzioni non
servono le memorie intermedie. Lo stato si può infatti riscrivere come una
somma di prodotti esterni, $\mathbf{S}_t =
\sum_{i\le t}\mathbf{u}_i\mathbf{k}_i^\top$, nella quale al posto del valore
compare uno **pseudo-valore**, $\mathbf{u}_t = \beta_t\big(\mathbf{v}_t -
\sum_{i<t}\mathbf{u}_i\,(\mathbf{k}_i^\top\mathbf{k}_t)\big)$. Lo
pseudo-valore dipende soltanto dalle chiavi e dagli pseudo-valori precedenti.

Dentro un blocco di $B$ token gli pseudo-valori si ricavano tutti insieme
risolvendo un sistema triangolare, nel quale ogni equazione usa soltanto le
soluzioni delle precedenti. Il costo è $O(B^2 d)$. Negli articoli la scrittura
dello stato con gli pseudo-valori prende il nome di rappresentazione *WY*. Al
blocco successivo passa soltanto la memoria di fine blocco, e così la delta
rule diventa addestrabile alla scala dei modelli linguistici.

La delta rule mostra il suo vantaggio nei compiti di **richiamo** (*recall*),
nei quali bisogna ritrovare il valore associato a una chiave incontrata in
precedenza. Con 340 milioni di parametri e a parità di dimensione dello stato,
DeltaNet supera GLA su tre compiti di richiamo costruiti su testi reali, SWDE,
SQuAD e FDA {cite}`yang2024deltanet`. A 1,3 miliardi di parametri, invece, non
si riesce a mantenere la parità di memoria: a quella dimensione DeltaNet ha uno
stato più piccolo di quello di GLA, e sui compiti di richiamo è GLA a
superarlo.

Rispetto all'accumulo puro, il vantaggio della correzione era già visibile nel
modello di Schlag e colleghi: su WikiText-103, nella configurazione piccola, la
perplessità di validazione scende da $37{,}1$ a $34{,}1$ (più è bassa, meglio
è) {cite}`schlag2021linear`.

La prova sull'errore di richiamo, ripetuta con la delta rule al posto della
somma, mostra il guadagno su piccola scala. Le chiavi hanno ancora norma
unitaria e la memoria è ancora $32\times 32$, ma in più a una chiave già usata
si riscrive un valore nuovo.

```python
import numpy as np

def scrivi(K, V, regola):
    """Memoria d x d dopo aver scritto le coppie (k, v) in ordine."""
    S = np.zeros((K.shape[1], K.shape[1]))
    for k, v in zip(K, V):
        scritto = v - S @ k if regola == "delta" else v   # delta: l'errore
        S += np.outer(scritto, k)
    return S

def prova(N, d=32, prove=2000, seme=0):
    rng = np.random.default_rng(seme)
    err = {"somma": [], "delta": []}     # richiamo delle N associazioni
    nuovo = {"somma": [], "delta": []}   # valore riscritto sotto la chiave 0
    for _ in range(prove):
        K = rng.standard_normal((N, d))
        K /= np.linalg.norm(K, axis=1, keepdims=True)   # chiavi di norma 1
        V = rng.standard_normal((N, d))
        v_nuovo = rng.standard_normal(d)
        for regola in err:
            S = scrivi(K, V, regola)
            letto = (S @ K.T).T
            err[regola].append((np.linalg.norm(letto - V, axis=1)
                                / np.linalg.norm(V, axis=1)).mean())
            k0 = K[0]
            scritto = v_nuovo - S @ k0 if regola == "delta" else v_nuovo
            S += np.outer(scritto, k0)
            nuovo[regola].append(np.linalg.norm(S @ k0 - v_nuovo)
                                 / np.linalg.norm(v_nuovo))
    return {r: (np.mean(err[r]), np.mean(nuovo[r])) for r in err}

for N in (8, 16, 32):
    r = prova(N)
    print(f"N={N:2d}  richiamo: somma {r['somma'][0]:.2f}, "
          f"delta {r['delta'][0]:.2f}  | riscrittura: "
          f"somma {r['somma'][1]:.2f}, delta {r['delta'][1]:.2f}")
```

```text
N= 8  richiamo: somma 0.46, delta 0.30  | riscrittura: somma 1.12, delta 0.00
N=16  richiamo: somma 0.68, delta 0.49  | riscrittura: somma 1.22, delta 0.00
N=32  richiamo: somma 0.99, delta 0.72  | riscrittura: somma 1.43, delta 0.00
```

[La delta rule riduce il limite di capacità, ma non lo elimina]{.pt-matita}. In
particolare, con $N = d$ il suo errore di richiamo resta $0{,}72$, contro
$0{,}99$ della somma. Sul valore riscritto la somma sbaglia di più del valore
stesso, perché restituisce il valore vecchio sommato a quello nuovo. Al
contrario, la delta rule lo restituisce senza errore, poiché le chiavi hanno
norma uno e $\beta_t = 1$.

## Unire oblio e correzione: Gated DeltaNet

Poiché gate e delta rule curano difetti diversi, si possono combinare. Il gate
scalare fa decadere tutta la memoria con lo stesso fattore: la svuota in
fretta, ma in modo uniforme e indiscriminato, senza sapere *che cosa* sta
scartando. La delta rule, al contrario, corregge in modo mirato singole chiavi,
ma non svuota la memoria, che tende a restare piena di tracce, per quanto
corrette. [I due rimedi sono dunque complementari]{.pt-matita}, e li riunisce
**Gated DeltaNet**, proposto da Yang (MIT) con Kautz e Hatamizadeh (NVIDIA) e
presentato alla conferenza ICLR nel 2025 {cite}`yang2024gateddelta`.

`````{tab} Elementare

Torna alla rubrica scritta sulla lavagna. Ogni volta che arriva una parola
nuova fai due gesti, in quest'ordine. Per prima cosa passi uno straccio su
tutta la lavagna: ciò che c'era sbiadisce, senza che tu guardi che cosa fosse.
Poi cerchi la voce che riguarda la parola appena letta, leggi che cosa dice
adesso e ci scrivi sopra soltanto la correzione, come hai fatto alla voce
«Mario».

I due gesti curano mali diversi, e ciascuno si regola per conto suo: lo
straccio con il suo ritmo, la correzione con la sua dose. Lo straccio fa
spazio, perché la lavagna non arrivi mai a riempirsi; la correzione tiene in
ordine le voci che restano, perché ciò che è scritto sia giusto. Se smetti di
passare lo straccio resta la sola correzione: le voci sono precise, ma prima o
poi la lavagna si riempie.

Se al contrario smetti di correggere resta il solo straccio, e il risultato
sorprende: non ottieni una lavagna che sbiadisce e su cui si sommano le voci
nuove, ma una lavagna che sbiadisce e non riceve più nessuna scrittura. È lo
stesso effetto incontrato alla voce «Mario»: la dose a zero spegneva la
correzione e, con lei, la scrittura, perché ciò che si scrive *è* la
correzione. Per questo Gated DeltaNet senza correzione è diverso da RetNet e da
Mamba-2, che sbiadiscono la lavagna e poi vi sommano la voce nuova a piena
forza. Insieme, invece, i due gesti fanno tutto il lavoro: scartano in fretta
ciò che non serve e tengono in ordine ciò che si conserva.

`````

`````{tab} Superiore

La ricorrenza combina, moltiplicandoli, i due fattori di transizione:

$$
\mathbf{S}_t = \mathbf{S}_{t-1}\big[\, \alpha_t\,(\mathbf{I} - \beta_t\, \mathbf{k}_t \mathbf{k}_t^\top)\,\big]
      + \beta_t\, \mathbf{v}_t\, \mathbf{k}_t^\top ,
$$

dove i due parametri svolgono ruoli distinti:

- $\alpha_t \in (0,1)$ è un gate scalare, parametrizzato come in Mamba-2: è il
  *decadimento globale*, che attenua l'intera memoria a ogni passo;
- $\beta_t \in (0,1)$ è la **forza di scrittura** della delta rule, cioè
  quanto si corregge la voce della chiave corrente, come in DeltaNet.

Per $\alpha_t \to 1$ si ritrova la delta rule pura, senza oblio e con le sole
correzioni. Il limite $\beta_t \to 0$ richiede invece attenzione, perché
$\beta_t$ compare anche nel termine di scrittura. La transizione si riduce sì
al gate scalare puro $\alpha_t \mathbf{I}$, ma insieme alla correzione si
spegne anche la scrittura, e resta $\mathbf{S}_t = \alpha_t
\mathbf{S}_{t-1}$: una memoria che decade a zero senza registrare più nulla.

Il decadimento scalare puro di RetNet e Mamba-2 non si ritrova come caso
particolare. In quei modelli il gate scalare accompagna una scrittura a
piena forza, mentre in Gated DeltaNet la forza di scrittura è lo stesso
$\beta_t$ che regola la correzione. Gated DeltaNet contiene come caso
particolare la delta rule pura, ma non il decadimento scalare puro, e si
colloca fra i due: dimentica in fretta ciò che non serve più *e* corregge con
precisione le voci che conserva.

Per parallelizzare il calcolo lungo la sequenza si estende la stessa
rappresentazione WY di DeltaNet, e in questo modo anche questa ricorrenza più
ricca resta addestrabile su contesti lunghi.

`````

## Le ricorrenze come regressione online

Accumulo, gate, delta rule e la loro combinazione sembrano accorgimenti
diversi, ma [si possono leggere tutti come passi di ottimizzazione online sullo
stesso problema]{.pt-matita}, con obiettivi e decadimenti diversi. Il problema
è una regressione lineare con bersaglio vettoriale, della stessa famiglia della
{doc}`retta di best fit
</MachineLearning/apprendimento-supervisionato>`: si cerca una matrice
$\mathbf{S}$ tale che $\mathbf{S}\mathbf{k}_t \approx \mathbf{v}_t$ per ogni
coppia letta. La regressione è *online* perché le coppie arrivano una alla
volta e ciascuna si usa una volta sola, senza la possibilità di rileggere le
precedenti.

`````{tab} Elementare

Ricordi la retta di best fit? Data una nuvola di punti, cercavamo la retta che
rende minimo l'errore quadratico, cioè la somma dei quadrati degli scarti fra i
valori veri e quelli previsti, e facevamo il calcolo tutto in una volta, con
l'intero dataset sotto gli occhi. Stimare un numero a partire da un altro, come
fa la retta, si chiama *regressione*.

La rubrica fa la stessa cosa, ma un dato alla volta, mentre il testo scorre: è
una regressione *online*, dove «online» non ha niente a che fare con internet e
vuol dire «mentre i dati arrivano, senza poterli rileggere». Il compito della
rubrica è imparare a rispondere bene, cioè a restituire l'informazione giusta
per ogni etichetta. A ogni parola arriva una nuova coppia (etichetta,
informazione), e la rubrica fa un piccolo passo per rispondere meglio.

Hai già visto questo passo con i numeri: la rubrica che rispondeva $7$, dopo
la correzione risponde $8{,}5$, e si avvicina al $10$ senza arrivarci in un
colpo solo. La delta rule non
*assomiglia* soltanto a un apprendimento: è un apprendimento, lo stesso delle
reti neurali, che guardano di quanto hanno sbagliato e si spostano un po’
nella direzione che riduce l'errore.

In questo quadro trovano posto anche gli altri due gesti. Sommare alla cieca è
lo stesso passo fatto con meno cura: chi lo compie non guarda l'errore, e
scrive l'informazione nuova come se sotto quell'etichetta non ci fosse ancora
niente. Il risultato coincide con quello del passo fatto bene soltanto quando
valgono insieme due condizioni: l'etichetta di adesso non somiglia a nessuna di
quelle già in rubrica, e la dose è piena. Se ne manca anche una sola, i due
modi si separano subito. A metà dose, ad esempio, la rubrica che corregge
scrive, già alla prima parola, la metà di quanto avrebbe scritto la somma alla
cieca.

Sbiadire, infine, è la cautela di chi impara di continuo, senza fermarsi mai.
A ogni passo avvicina un po’ allo zero tutto ciò che ha imparato fino a quel
momento, perché i vecchi risultati non si accumulino senza fine, e decide
parola per parola di quanto avvicinarlo.

`````

`````{tab} Superiore

Definiamo, a ogni passo, l'obiettivo di regressione online

$$
\ell_t(\mathbf{S}) = \tfrac{1}{2}\,\lVert \mathbf{S}\,\mathbf{k}_t - \mathbf{v}_t \rVert^2 ,
$$

cioè il compito di associare la chiave $\mathbf{k}_t$ al valore
$\mathbf{v}_t$, dove $\mathbf{S}$ è la memoria da addestrare. Il suo gradiente
rispetto a $\mathbf{S}$ è

$$
\nabla_{\mathbf{S}}\,\ell_t = (\mathbf{S}\,\mathbf{k}_t - \mathbf{v}_t)\, \mathbf{k}_t^\top ,
$$

e un singolo passo di discesa del gradiente con learning rate $\beta_t$, a
partire da $\mathbf{S}_{t-1}$, dà

$$
\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t\,(\mathbf{S}_{t-1} \mathbf{k}_t - \mathbf{v}_t)\, \mathbf{k}_t^\top
    = \mathbf{S}_{t-1}\,(\mathbf{I} - \beta_t\, \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t\, \mathbf{v}_t\, \mathbf{k}_t^\top .
$$

Si ottiene la delta rule di DeltaNet, che coincide con il passo di
gradiente *esatto* su $\ell_t$. Questa lettura, resa esplicita da Yang e
colleghi {cite}`yang2024deltanet`, risale a Widrow e Hoff
{cite}`widrow1960adaptive`. Le altre ricorrenze sono versioni meno fedeli dello
stesso passo.

L'accumulo puro dell'attenzione lineare scrive $\mathbf{v}_t
\mathbf{k}_t^\top$ senza sottrarre la risposta che la memoria già dà. Equivale
a trascurare il termine $\mathbf{S}_{t-1} \mathbf{k}_t$ nel gradiente,
cioè a compiere il passo esatto, con learning rate unitario, sull'obiettivo
*linearizzato* $-\mathbf{v}_t^\top \mathbf{S}\, \mathbf{k}_t$. Il passo
coincide con quello su $\ell_t$ soltanto se valgono due condizioni: la memoria
non deve avere ancora nulla da dire sulla chiave corrente
($\mathbf{S}_{t-1} \mathbf{k}_t = \mathbf{0}$, per esempio con chiavi
mutuamente ortogonali) *e* la scrittura deve essere a piena forza,
$\beta_t = 1$.

La prima condizione, da sola, non basta. Con chiavi ortonormali, ad esempio, la
delta rule scrive $\beta_t\, \mathbf{v}_t \mathbf{k}_t^\top$ dove l'accumulo
scrive $\mathbf{v}_t \mathbf{k}_t^\top$: con $\beta_t =
0{,}5$ le due memorie differiscono già al primo token, di un fattore due.

In questa lettura il gate $\alpha_t$ è un **weight decay adattivo**: è la
contrazione $\mathbf{S} \leftarrow \alpha_t \mathbf{S}$, regolata token per
token, che l'ottimizzazione applica perché i vecchi coefficienti non si
accumulino senza limite. Accumulo, gate e delta rule si leggono dunque tutti
come un passo di ottimizzazione online sul compito di associare chiavi a
valori. Da una ricorrenza all'altra cambiano l'obiettivo, quadratico per la
delta rule e lineare per l'accumulo, e il decadimento dei pesi, che è il gate.

Nel quadro proposto da Liu e colleghi ogni aggiornamento è la soluzione in
forma chiusa di un obiettivo online, e l'articolo su Gated DeltaNet raccoglie
questi aggiornamenti in una tabella, dall'attenzione lineare a Mamba-2 e a
DeltaNet {cite}`liu2024longhorn,yang2024gateddelta`. Il quadro però non
comprende tutte le architetture: ne restano fuori RWKV-4, il cui stato è un
vettore per canale senza associazioni chiave → valore, e la cella sLSTM di
xLSTM, la cui ricorrenza non è lineare.

`````

La {numref}`fig-famiglia-ricorrenze-lineari` ordina lo «zoo» delle memorie
dell'attenzione lineare e degli {doc}`State Space Model
</StateSpaceModel/overview>`: parte dalla memoria che conserva tutto e sale un
gradino alla volta, fino all'ultima, che unisce oblio e correzione. Nella
figura compaiono anche due modelli trattati per esteso altrove: RWKV-6, la
sesta versione di un'architettura presentata con le
{doc}`architetture lineari </AttenzioneLineare/architetture-lineari>`, che fa
decadere la memoria canale per canale come GLA, e Mamba-2, che si studia da
vicino con gli State Space Model.

```{figure} ../figures/famiglia-ricorrenze-lineari.svg
:name: fig-famiglia-ricorrenze-lineari
:alt: Cinque riquadri affiancati, sotto una freccia che va da «accumulo puro» a «oblio + correzione mirata», mostrano la matrice di transizione di stato di ciascuna ricorrenza lineare. Primo riquadro, attenzione lineare, matrice identità I, la sola diagonale piena e il fondo vuoto. Secondo riquadro, RetNet e Mamba-2, alpha per identità, la diagonale uniforme ma di tinta più chiara, cioè scalata da un unico fattore. Terzo riquadro, GLA e RWKV-6, Diag(alpha), la diagonale a segmenti di intensità diversa. Quarto riquadro, DeltaNet, identità meno beta k k trasposto, la diagonale piena su un fondo velato che occupa tutto il quadrato, perché la correzione di rango uno tocca anche fuori dalla diagonale. Quinto riquadro, Gated DeltaNet, alpha per parentesi identità meno beta k k trasposto, con la diagonale scalata del secondo riquadro sopra il fondo velato del quarto.
:width: 85%

Lo «zoo» delle memorie, ordinate da quella che sa fare meno a quella che sa
fare di più. Ogni quadrato mostra che cosa resta della memoria del passo
precedente, colonna per colonna: sulla diagonale quanto ciascuna colonna
conserva di sé, fuori dalla diagonale quanto riceve dalle altre. Una diagonale
piena conserva tutto; una diagonale scolorita attenua tutto allo stesso modo;
una diagonale a segmenti attenua canale per canale; un fondo velato cancella la
voce che si sta per riscrivere. L'ultimo riquadro unisce la diagonale
scolorita del secondo e il fondo velato del quarto. Il resto del meccanismo
cambia poco da un riquadro all'altro.
```

La tabella riassume la stessa progressione: cinque modi di far sopravvivere
la memoria del passo precedente, dal più semplice al più raffinato.

`````{tab} Elementare

```{table}
:widths: 26 74

| Modello | Che cosa fa della memoria di ieri |
| :--- | :--- |
| Attenzione lineare | La tiene tutta, intatta, e ci somma sopra la voce nuova. |
| Mamba-2 / RetNet | La sbiadisce tutta allo stesso ritmo, poi ci somma sopra la voce nuova. I due si distinguono per il ritmo: RetNet lo fissa una volta per tutte, Mamba-2 lo ricalcola a ogni parola. |
| GLA | La sbiadisce zona per zona, ogni zona al suo ritmo, poi ci somma sopra la voce nuova. |
| DeltaNet | Non la sbiadisce, ma prima di scrivere sbianchetta la vecchia voce dell'etichetta che sta per riscrivere (e solo quella), tanto quanto dice la dose, e al suo posto scrive la nuova, nella stessa misura. |
| Gated DeltaNet | Le due cose insieme: sbiadisce tutto, e in più cancella e riscrive la voce di turno. |
```

Le cinque righe raccontano una storia sola: da un modello all'altro cambia
soprattutto la prima parte di ogni riga, quella che dice che cosa resta di ciò
che era scritto prima. Il resto è comune a tutti e cinque: la memoria che non
cresce mai, la voce che si somma sotto la sua etichetta, il modello che si
allena su tutto il testo in una volta e poi scrive una parola alla volta. Le
differenze di contorno sono due. Nelle due righe che correggono, la dose decide
anche quanto si scrive. Inoltre, per allenarsi su tutto il testo in una volta,
ciascun modello usa un accorgimento di calcolo diverso, e quello dei modelli
che correggono è stato il più difficile da trovare.

`````

`````{tab} Superiore

| Metodo | Aggiornamento di $\mathbf{S}_t$ | Transizione di stato |
| :--- | :--- | :--- |
| Attenzione lineare | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t\, \mathbf{k}_t^\top$ | $\mathbf{I}$ (identità) |
| Mamba-2 / RetNet | $\mathbf{S}_t = \alpha_t\, \mathbf{S}_{t-1} + \mathbf{v}_t\, \mathbf{k}_t^\top$ | $\alpha_t \mathbf{I}$ (decadimento scalare, fisso in RetNet e ricalcolato a ogni passo in Mamba-2; commuta con lo stato) |
| GLA | $\mathbf{S}_t = \mathbf{S}_{t-1}\operatorname{Diag}(\boldsymbol{\alpha}_t) + \mathbf{v}_t\, \mathbf{k}_t^\top$ | $\operatorname{Diag}(\boldsymbol{\alpha}_t)$ (decadimento diagonale, un gate per canale) |
| DeltaNet | $\mathbf{S}_t = \mathbf{S}_{t-1}(\mathbf{I} - \beta_t\, \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t\, \mathbf{v}_t\, \mathbf{k}_t^\top$ | $\mathbf{I} - \beta_t\, \mathbf{k}_t \mathbf{k}_t^\top$ (Householder generalizzata) |
| Gated DeltaNet | $\mathbf{S}_t = \mathbf{S}_{t-1}\big[\alpha_t(\mathbf{I} - \beta_t\, \mathbf{k}_t \mathbf{k}_t^\top)\big] + \beta_t\, \mathbf{v}_t\, \mathbf{k}_t^\top$ | $\alpha_t(\mathbf{I} - \beta_t\, \mathbf{k}_t \mathbf{k}_t^\top)$ (gated-delta) |

Letta dall'alto in basso, la tabella mostra che le ricorrenze si distinguono
soprattutto per la transizione di stato, cioè per il fattore che moltiplica
$\mathbf{S}_{t-1}$. Sono comuni a tutte lo stato di dimensione fissa, la
scrittura per prodotto esterno e la doppia forma, parallela per l'addestramento
e ricorrente per la generazione. Cambiano invece l'algoritmo che rende
efficiente la forma parallela e, nelle due righe con la delta rule, il fattore
$\beta_t$ nel termine di scrittura. Per la delta rule l'algoritmo richiede la
rappresentazione WY, mentre GLA ha bisogno di un secondo livello di blocchi per
la stabilità numerica {cite}`yang2024gla`.

`````

Lo schema della tabella è comune alle ricorrenze lineari, e gli State Space
Model (in sigla SSM) vi arrivano per un'altra strada, quella dei sistemi
dinamici. Mamba-2, il modello che fa decadere tutta la memoria allo stesso
ritmo ma ricalcola il ritmo parola per parola, compare sia fra le attenzioni
lineari sia fra gli SSM, e fa da ponte fra le due famiglie. I suoi autori,
infatti, lo scrivono in due modi, una volta come memoria che si aggiorna e una
volta come attenzione, e chiamano **dualità** questa doppia scrittura.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il registro che si limita a sommare ha due difetti: non dimentica, e il
  foglio si satura di tracce sovrapposte; non corregge, e una voce sbagliata
  resta scritta. Sono mali diversi, e si curano in due modi diversi.
- Per dimenticare si lascia sbiadire il gesso a ogni passo, e la lavagna
  fa spazio: con un fattore di $0{,}9$, dopo dieci passi una voce vale circa
  un terzo. Si perde però anche qualcosa che sarebbe servito. Il ritmo si può
  fissare una volta per tutte, ricalcolare parola per parola o ricalcolare
  zona per zona della lavagna: sono tre gradini, dal più grossolano al più
  selettivo, come la differenza fra abbassare le luci di tutta la stanza e
  regolare ogni lampada.
- Per correggere, prima di scrivere si consulta la rubrica e si annota
  soltanto la differenza fra la risposta che dà e quella giusta, in una dose
  fra zero e uno. A dose piena la voce viene sovrascritta, purché l'etichetta
  non sia scritta più marcata del dovuto; a dose zero resta com'era. È la
  regola di Widrow e Hoff. Per anni è rimasta lenta sui testi lunghi, perché
  si applica una parola dopo l'altra, finché non si è trovato il modo di
  applicarla a blocchi, in parallelo.
- Gated DeltaNet unisce i due gesti, che sono complementari: sbiadire
  alleggerisce tutta la lavagna ma non sa che cosa scarta, correggere sistema
  una voce alla volta ma non svuota nulla.
- Tutte le ricorrenze hanno un filo comune: ciascuna è un piccolo passo di
  apprendimento compiuto mentre il testo scorre, una parola alla volta,
  sempre sullo stesso compito: «data questa etichetta, rispondi con questa
  informazione». È la retta di best fit aggiustata di continuo. Correggere è il
  passo fatto bene; sommare alla cieca dà lo stesso risultato solo se
  l'etichetta nuova non somiglia a nessuna di quelle già scritte *e* la dose è
  piena; sbiadire impedisce alla memoria di gonfiarsi.
- Da un'architettura all'altra cambia soprattutto il modo in cui la memoria di
  ieri sopravvive a oggi; ciò che si scrive cambia poco, al più nella dose.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'accumulo puro dell'attenzione lineare ha due difetti: non dimentica, e la
  memoria si satura; non corregge, e le voci sbagliate restano. Gate e delta
  rule li curano separatamente: il gate libera memoria ma dimentica anche ciò
  che serve, la delta rule corregge ma non svuota la memoria.
- Il cancello di dimenticanza moltiplica la memoria per un fattore in
  $(0,1)$, che è scalare e fisso in RetNet, scalare e data-dipendente in
  Mamba-2, diagonale e data-dipendente in GLA: la selettività cresce in
  quest'ordine, fino al decadimento canale per canale di GLA.
- La delta rule è la regola di Widrow–Hoff. Schlag e colleghi, che
  riconoscono nell'attenzione lineare un *fast weight programmer* di
  Schmidhuber, nel 2021 la mettono al posto dell'accumulo puro, nel modello da
  loro chiamato Delta Network. La regola scrive solo l’errore
  $\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t$, moltiplicato per
  $\beta_t \in (0,1)$: per $\beta_t \to 1$ e chiave di norma unitaria
  sovrascrive la voce, per $\beta_t \to 0$ la lascia com'è. Yang e colleghi
  (2024) l'hanno resa parallelizzabile con la rappresentazione WY,
  $\mathbf{S}_t = \sum_{i\le t}\mathbf{u}_i\mathbf{k}_i^\top$, nella quale gli
  pseudo-valori di ogni blocco si ricavano da un sistema triangolare.
- Gated DeltaNet combina i due meccanismi, che sono complementari: $\alpha_t$
  fa decadere la memoria in modo globale, $\beta_t$ corregge in modo mirato, e
  il modello dimentica in fretta *e* aggiorna con precisione le voci che
  conserva.
- Accumulo, gate e delta rule sono passi di ottimizzazione online sullo stesso
  problema di regressione, $\mathbf{S}\mathbf{k}_t \approx
  \mathbf{v}_t$. La delta rule è il passo di gradiente su
  $\ell_t = \tfrac12\lVert\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\rVert^2$;
  l'accumulo è il passo su un obiettivo lineare, e coincide con il precedente
  solo se $\mathbf{S}_{t-1}\mathbf{k}_t = \mathbf{0}$ *e* $\beta_t = 1$; il
  gate è un decadimento dei pesi {cite}`liu2024longhorn,yang2024gateddelta`.
  Restano fuori da questo quadro RWKV-4 e la sLSTM.
- Da un'architettura all'altra cambia soprattutto la transizione di
  stato ($\mathbf{I} \to \alpha_t \mathbf{I} \to
  \operatorname{Diag}(\boldsymbol{\alpha}_t) \to
  \mathbf{I}-\beta_t \mathbf{k}_t \mathbf{k}_t^\top
  \to \alpha_t(\mathbf{I}-\beta_t \mathbf{k}_t \mathbf{k}_t^\top)$).
  Restano comuni lo stato fisso, la scrittura per prodotto esterno e la doppia
  forma; cambiano il fattore $\beta_t$ nella scrittura delle ricorrenze con la
  delta rule e l'algoritmo che rende efficiente la forma parallela.
```

`````

---
titolo_ricerca: "State space model: un sistema che riassume il passato"
descrizione: "Che cos'è un modello a spazio degli stati, come descrive un
  sistema che evolve nel tempo e come questa idea porta fino a Mamba."
---
# State Space Model

```{image} ../figures/aperture/state-space-model.png
:class: pt-apertura only-light
:width: 100%
:alt: Una capsula spaziale che segue una traiettoria a puntini verso una falce di Luna.
```

```{image} ../figures/aperture/state-space-model-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una capsula spaziale che segue una traiettoria a puntini verso una falce di Luna.
```

C'è un'idea che l'ingegneria usa da oltre mezzo secolo per descrivere qualunque
sistema che evolve nel tempo: un termostato, la traiettoria di un razzo, un
circuito elettrico. Si chiama **modello a spazio degli stati** (*state space
model*, in sigla SSM). Il modello lavora su un segnale, cioè su una grandezza
che cambia nel tempo: il livello dell'acqua in una vasca, un suono, una
sequenza di parole. Con poche equazioni riassume tutto il passato del segnale
in uno **stato** interno, e a partire da questo stato prevede il futuro. È la
matematica del filtro di Kalman, che la NASA adottò nei primi anni Sessanta per
studiare la navigazione delle capsule Apollo.

Nell'intelligenza artificiale questo modello porta, per un'altra strada, allo
stesso traguardo del {doc}`capitolo sull'attenzione lineare
</AttenzioneLineare/overview>`: il lavoro necessario per elaborare un testo
cresce in proporzione alla sua lunghezza, e non al quadrato della lunghezza.

Questa strada si apre nell'autunno del 2021, quando Albert Gu, Karan Goel e
Christopher Ré trovano il modo di far funzionare quelle equazioni, vecchie di
sessant'anni, dentro uno strato di rete neurale a un costo sostenibile. Le
mettono alla prova sul *Long Range Arena* {cite}`tay2021long`, un insieme di
sei compiti scelti per misurare le dipendenze a lunghissimo raggio, cioè i
legami fra parti lontane di una sequenza. In un giallo, ad esempio, per capire
l'ultima pagina bisogna ricordare il nome che compariva alla prima.

Le sequenze di questi compiti sono lunghe da mille a sedicimila passi. Un
«passo» è un elemento della sequenza: una parola, un pixel, un campione audio
(uno dei tanti valori, migliaia al secondo, con cui si registra un suono). Il
modello di Gu, Goel e Ré, **S4** {cite}`gu2022s4`, riesce dove i Transformer e
le reti ricorrenti erano in difficoltà, ed è il primo a risolvere il compito
più lungo, quello in cui il legame da riconoscere si estende per sedicimila
passi.

## Un sistema che riassume il passato

`````{tab} Elementare

Segui il livello dell'acqua in una vasca, dove l'acqua entra ed esce di
continuo. Non ti serve ricordare ogni singola goccia che è entrata o uscita: ti
basta un numero solo, quanta acqua c'è adesso. Quel numero riassume tutta la
storia della vasca, e si chiama stato.

Il livello cambia sempre per le stesse cause. Dal rubinetto entra acqua, e il
livello sale. Dallo scarico, che è socchiuso, l'acqua esce: più acqua c'è nella
vasca, più in fretta il livello cala, e così ogni minuto resta una frazione
dell'acqua che c'era. Sul fianco della vasca, infine, un galleggiante muove un
ago su una scala graduata: a chi ti chiede della vasca rispondi con il valore
che l'ago segna. La regola della vasca è fatta soltanto di questo: che cosa
entra, quanto resta di ciò che c'era, e che cosa si legge sull'ago.

Resta da scegliere ogni quanto tempo guardare l'ago. L'acqua scorre senza
interruzione, mentre tu annoti il valore dell'ago una volta al minuto: di ciò
che accade fra un'annotazione e la successiva hai soltanto una ricostruzione.
Se annoti spesso, ti sfugge poco dell'acqua che è entrata; se annoti di rado,
può passare un getto intero senza che tu lo veda, e la ricostruzione diventa
grossolana.

Supponi che dal rubinetto entrino due litri al minuto, e che ogni minuto lo
scarico porti via metà dell'acqua che trova nella vasca. Parti dalla vasca
vuota e segui l'ago, minuto dopo minuto: zero, due, tre (metà di due, più i due
che entrano), 3,5, 3,75, 3,875. Il livello sale sempre più lentamente e si
assesta sui quattro litri. Intanto ogni getto, cioè l'acqua entrata in un certo
minuto, sbiadisce: nella vasca ne resta sempre meno. Del getto entrato cinque
minuti fa resta un trentaduesimo, e di quello entrato mezz'ora fa meno di un
miliardesimo.

Uno *state space model* fa la stessa cosa con una sequenza. Dentro il modello
una parola è una fila di qualche centinaio di numeri, detti *canali*. Ogni
canale ha la sua schiera di vasche, qualche decina: ciascuna ha il suo scarico,
tutte sono alimentate dal numero che la parola porta su quel canale, e un ago
le legge tutte insieme. A ogni parola che arriva tutte le vasche si aggiornano,
ognuna al ritmo del suo scarico. Il numero delle vasche si decide prima di
cominciare a leggere e poi non cambia più, per quanto lungo sia il testo. Il
principio è lo stesso della
{doc}`rete ricorrente </NaturalLanguageProcessing/modelli-sequenza>`; qui però
il rubinetto, lo scarico e l'ago seguono le regole con cui l'ingegneria
descrive i sistemi che evolvono nel tempo.

Proprio perché la regola non cambia mai, al 3,875 letto sull'ago si arriva per
due strade. La prima procede passo dopo passo: dal livello di prima si ricava
quello di adesso, un minuto alla volta. La seconda fa il calcolo tutto insieme:
somma i getti entrati da quando la vasca era vuota, ciascuno sbiadito secondo
il tempo trascorso da quando è entrato. La somma è 2 + 1 + 0,5 + 0,25 + 0,125 e
dà lo stesso numero: ogni addendo è un getto di due litri moltiplicato per la
quota che ne resta.

Le quote di sbiadimento, 1, 0,5, 0,25, 0,125 e così via, dicono quanto resta di
un litro entrato adesso, un minuto fa, due minuti fa, tre minuti fa. Sono le
stesse a ogni minuto e, messe in fila, formano un *filtro*: una fila di pesi da
far scorrere lungo la sequenza dei getti. Al minuto successivo il filtro scorre
di un posto e copre sei getti: in coda alla somma si aggiunge 0,0625, il getto
più vecchio sbiadito cinque volte, e si arriva a 3,9375. La vasca dà lo stesso
risultato: metà di 3,875, più i due litri nuovi.

Con il filtro, inoltre, nessun minuto deve aspettare il risultato di un altro,
e per questo il filtro si può far scorrere su tutta la sequenza in una volta
sola. [Le due strade sono quindi lo stesso calcolo, visto da due
lati]{.pt-matita}: è la **doppia natura** del modello. Lo si addestra seguendo
la seconda strada, che è veloce perché calcola tutti i passi insieme. Per
usarlo si segue invece la prima, che è economica perché a ogni parola gli basta
il riassunto del passo precedente.

Tutto questo vale finché nessuno tocca il rubinetto e lo scarico. Se qualcuno
restasse accanto alla vasca a regolarli minuto per minuto, in base all'acqua
che sta arrivando, le quote di sbiadimento cambierebbero a ogni minuto. Non ci
sarebbe più un'unica fila di quote valida per l'intera storia, e quindi nemmeno
un filtro da far scorrere in una volta sola. Restano dei modi di calcolare
tutto insieme, ma vanno trovati da capo.

`````

`````{tab} Superiore

L'elemento di base è un sistema lineare a tempo continuo, che trasforma un
ingresso $u(t)$ in un'uscita $y(t)$ attraverso uno stato latente
$\mathbf{h}(t)$:

$$
\mathbf{h}'(t) = \mathbf{A}\, \mathbf{h}(t) + \mathbf{B}\, u(t), \qquad y(t) = \mathbf{C}\, \mathbf{h}(t).
$$

La matrice $\mathbf{A}$ governa la dinamica interna (come lo stato evolve in
assenza di ingresso); $\mathbf{B}$ stabilisce come l'ingresso entra nello
stato, e $\mathbf{C}$ come dallo stato si ottiene l'uscita. Per applicare il
sistema a una sequenza discreta lo si discretizza con un passo $\Delta$. Si
ottiene così la ricorrenza $\mathbf{h}_t = \bar{\mathbf{A}}\,
\mathbf{h}_{t-1} + \bar{\mathbf{B}}\, x_t$, dove $x_t$ è l'ingresso campionato
al passo $t$ e $\bar{\mathbf{A}}, \bar{\mathbf{B}}$ sono le versioni discrete
di $\mathbf{A}$ e $\mathbf{B}$.

[Finché i parametri sono costanti nel tempo, questa ricorrenza ha una doppia
natura]{.pt-matita}. La si può calcolare passo per passo, come una RNN, e in
questo caso l'inferenza ha un costo costante *per token*. In alternativa, se lo
stato iniziale è nullo, la si può calcolare tutta in una volta come una
convoluzione, e questo permette l'addestramento parallelo. È la stessa doppia
natura, parallela e ricorrente, incontrata nel
{doc}`capitolo sull'attenzione lineare </AttenzioneLineare/overview>`,
raggiunta qui a partire dalla teoria dei segnali.

Il passo $\Delta$ determina un compromesso fra memoria e ingresso. Consideriamo
la discretizzazione *zero-order hold*, che tiene l'ingresso costante
all'interno del passo: è un'ipotesi tanto più grossolana quanto più il passo è
lungo. Con questa discretizzazione, e con $\mathbf{A}$ stabile (autovalori a
parte reale negativa), $\bar{\mathbf{A}} = \exp(\Delta\mathbf{A})$ tende
all'identità per $\Delta \to 0$: lo stato si conserva e l'ingresso, scalato da
$\bar{\mathbf{B}} \approx \Delta\mathbf{B}$, conta poco. Per $\Delta$ grande,
al contrario, $\bar{\mathbf{A}}$ tende a zero: il passato si dimentica
rapidamente e prevale l'ingresso corrente.

Senza l'invarianza nel tempo, con $\bar{\mathbf{A}}_t$ e $\bar{\mathbf{B}}_t$
diversi a ogni passo (come accade quando $\Delta$ dipende dall'ingresso), non
esiste più un unico filtro da far scorrere sulla sequenza, e la forma
convoluzionale viene meno. Il calcolo in blocco si recupera con lo *scan*
parallelo, che fonde i passi a coppie, poi a gruppi di quattro, e così via: lo
permette l'associatività della loro composizione.

`````

## Due strade, una meta

L'attenzione lineare e gli *state space model* nascono in ambiti diversi e
arrivano alla stessa famiglia. I modelli di questa famiglia conservano uno
stato di dimensione fissa e a ogni parola lo aggiornano con una
regola lineare: il nuovo stato è il vecchio stato, trasformato, più ciò che
entra in quel momento. In formula, $\mathbf{h}_t =
\mathbf{A}_t\,\mathbf{h}_{t-1} + \mathbf{b}_t$, dove $\mathbf{A}_t$ e
$\mathbf{b}_t$ possono dipendere dalla parola in arrivo ma non dallo stato.
Questi modelli si addestrano elaborando tutta la sequenza in una volta sola, e
poi generano una parola alla volta senza che la memoria cresca.

Il nome per esteso di questa famiglia è rete ricorrente lineare a stato di
dimensione fissa, e designa le ricorrenze lineari elencate nella
{doc}`sezione sulla scrittura in memoria
</AttenzioneLineare/scrivere-nella-memoria>` dell'attenzione lineare. Ogni
parte del nome indica una proprietà. La rete è «ricorrente» perché ogni passo
parte dal risultato del passo precedente, ed è «lineare» perché il nuovo stato
è una funzione lineare del vecchio: qui la parola descrive com'è fatta
l'operazione, non quanto costa calcolarla. Lo stato è «di dimensione fissa»
perché non cresce mai. L'attenzione lineare arriva a questa famiglia partendo
dal meccanismo di attenzione, gli *state space model* partendo dai sistemi
dinamici.

```{figure} ../figures/mamba-2023.svg
:name: fig-attenzione-vs-ssm
:alt: "Due schemi affiancati sulla stessa sequenza di token. A sinistra, sotto il titolo Attention, l'attenzione piena: archi collegano ogni token a tutti gli altri, e il numero di connessioni cresce col quadrato della lunghezza (costo proporzionale a n²). A destra, sotto il titolo State space selettivo, una fila di quadrati collegati da frecce è lo stato, che si aggiorna passando da un token al successivo; sul collegamento verticale fra ciascun token e lo stato sta un piccolo rombo ocra, il selettore che decide, token per token, quanto di ciò che arriva entra nello stato (costo proporzionale a n)."
:width: 100%

Due modi di conservare il passato. L'attenzione lo tiene per intero e lo
rilegge; la ricorrenza lo riassume in uno stato di dimensione fissa e vi scrive
sopra, decidendo di volta in volta che cosa scrivere. Sotto ogni schema è
indicato il costo, dove $n$ è la lunghezza della sequenza e $\propto$ si legge
«proporzionale a». Il rombo è il selettore, e rappresenta la selettività: non
va confuso con il filtro fisso della forma convoluzionale, che un modello
selettivo non ha più.
```

La {numref}`fig-attenzione-vs-ssm` mostra il vantaggio: un costo proporzionale
a $n$ invece che a $n^2$. Tuttavia [uno stato di dimensione fissa deve prima o
poi dimenticare qualcosa]{.pt-matita}. La selettività, rappresentata dal rombo
sul lato destro, decide *che cosa* scrivere nello stato e che cosa scartare, in
funzione di ciò che sta arrivando. Non rende però lo stato più grande: cambia
soltanto il modo in cui se ne usa lo spazio. Il limite quindi rimane, e ne
tratta la sezione {doc}`Panorama e limiti
</StateSpaceModel/panorama-e-limiti>`.

Con Mamba-2 {cite}`dao2024mamba2`, che nella sezione sulla scrittura in memoria
occupava una riga della tabella delle ricorrenze, le due strade si incontrano
in un punto preciso. Consideriamo uno *state space model* la cui transizione,
cioè la trasformazione applicata al vecchio stato, è uno scalare: in questo
modello tutto lo stato si attenua alla stessa velocità. Un modello di questo
tipo calcola la stessa funzione di un'attenzione lineare mascherata, cioè di
un'attenzione senza softmax che guarda solo all'indietro. In questa attenzione
il confronto fra due parole è pesato da quanto della prima resta nello stato
quando arriva la seconda. Le due famiglie si incontrano in questo caso
particolare; negli altri restano imparentate.

Resta un vincolo: la forma a convoluzione, in cui un filtro unico scorre
sull'intera sequenza, vale solo se il sistema è **invariante nel tempo**, cioè
se applica le stesse regole a ogni passo. Mamba, il modello che Albert Gu e Tri
Dao presentano alla fine del 2023 {cite}`gu2023mamba`, rinuncia a questa
invarianza. Rende infatti il sistema *selettivo*, cioè capace di decidere in
base al contenuto che cosa ricordare e che cosa dimenticare, e in cambio perde
il filtro unico. Il calcolo dell'intera sequenza in una volta sola resta
comunque possibile, ma si ottiene in un altro modo.

## Dai sistemi dinamici a Mamba

Il percorso si svolge in quattro tappe, dall'idea di base alla frontiera della
ricerca.

**Dai sistemi dinamici a S4**: che cos'è un sistema che riassume il passato in
pochi numeri, come lo si adatta a una sequenza fatta di passi separati, e come
gli si dà una memoria lunga. La memoria lunga si ottiene con il metodo HiPPO,
che indica da quali numeri partire, e con S4, che rende questo metodo veloce da
calcolare.

**Mamba**: come si insegna al modello a scegliere, invece di trattare tutte le
parole allo stesso modo, e che cosa si perde con questa scelta (la
convoluzione). La velocità si recupera con due accorgimenti. Il primo è lo
*scan* parallelo, che sfrutta una proprietà delle ricorrenze lineari: due passi
si fondono in un passo dello stesso tipo. Il secondo è un algoritmo che tiene
lo stato nella memoria veloce della GPU.

**La dualità**: la scoperta che questo modello, quando la sua transizione è uno
scalare, calcola la stessa funzione di un'attenzione lineare mascherata (la
formula dei Transformer senza la softmax). Scriverlo in questa forma permette
inoltre di usare i *tensor core*, le unità della GPU dedicate al prodotto fra
matrici. Seguono le tre novità di Mamba-3.

**Panorama e limiti**: una mappa che riunisce gli *state space model* e
l'attenzione lineare, il collo di bottiglia di uno stato di dimensione fissa, e
le architetture ibride, che alternano pochi strati di attenzione a molti strati
lineari.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello a spazio degli stati (in sigla SSM) condensa tutto quello che ha
  letto in un riassunto di dimensione sempre uguale, e lo aggiorna a ogni
  parola. Le sue equazioni sono le stesse con cui l'ingegneria descrive un
  termostato o la traiettoria di un razzo. S4 {cite}`gu2022s4` trova il modo di
  farle funzionare dentro una rete neurale a un costo sostenibile, ed è il
  primo a risolvere il compito del *Long Range Arena* in cui il legame da
  riconoscere è lungo sedicimila passi.
- Il problema che questi modelli risolvono è un problema di costo: far guardare
  ogni parola a tutte le altre ha un costo quadratico (con un testo doppio il
  lavoro è quadruplo). Qui invece il costo cresce di pari passo con la
  lunghezza del testo: è il costo lineare.
- Finché le regole non cambiano da un passo all'altro, lo stesso calcolo si può
  eseguire in due modi: passo dopo passo, che è il modo economico per generare,
  oppure con un solo filtro fatto scorrere sull'intera sequenza, che è il modo
  veloce per addestrare. È la doppia natura del modello, la stessa già
  incontrata con l'attenzione lineare.
- Mamba {cite}`gu2023mamba`, il modello che Albert Gu e Tri Dao presentano alla
  fine del 2023, abbandona la regola fissa. Lascia che sia la parola in arrivo
  a decidere quanto scrivere e quanto dimenticare (è la selettività), e in
  cambio rinuncia al filtro unico. Mamba-2 {cite}`dao2024mamba2` mostra poi che
  un SSM, nella sua versione più semplice (quella in cui tutto lo stato
  sbiadisce alla stessa velocità), esegue lo stesso calcolo di un'attenzione
  senza softmax che guarda solo all'indietro. Le due famiglie si incontrano in
  questo caso particolare; negli altri restano imparentate.
- Il percorso: dai sistemi dinamici a S4 → Mamba (scegliere, e restare veloci)
  → la dualità (Mamba-2 e Mamba-3) → panorama, limiti e ibridi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Uno *state space model* riassume il passato in uno stato di dimensione fissa,
  con equazioni che l'ingegneria usa da decenni per i sistemi dinamici. S4
  {cite}`gu2022s4` trova la parametrizzazione che rende efficiente il calcolo
  di queste equazioni, e con essa risolve per primo Path-X, il compito del
  *Long Range Arena* a $16\,384$ passi su cui tutti i lavori precedenti
  fallivano.
- Una volta discretizzato, un SSM invariante nel tempo ha una doppia natura: è
  ricorrente, con inferenza a costo costante per token, ed è convoluzionale se
  lo stato iniziale è nullo, con addestramento parallelo. È la stessa doppia
  natura dell'attenzione lineare, raggiunta per un'altra strada.
- Mamba {cite}`gu2023mamba` introduce la selettività e rinuncia così
  all'invarianza nel tempo, e con essa alla forma convoluzionale; il
  parallelismo si recupera per un'altra via, lo scan. Mamba-2
  {cite}`dao2024mamba2` mostra che un SSM a transizione scalare,
  $\bar{\mathbf{A}}_t = a_t\mathbf{I}$, calcola la stessa funzione di
  un'attenzione lineare mascherata. Le due famiglie si incontrano in questo
  caso particolare; negli altri restano imparentate.
- Il percorso: dai sistemi dinamici a S4 → Mamba (selezione e scan) → la dualità
  (Mamba-2 e Mamba-3) → panorama, limiti e ibridi.
```

`````

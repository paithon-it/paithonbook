---
titolo_ricerca: "Collasso nell'auto-supervisione e come misurarlo"
descrizione: "Perché i metodi auto-supervisionati rischiano di collassare, che
  cosa garantisce il punteggio contrastivo e con che cosa si può sostituire per
  valutarli."
---
# Perché non collassa, e come si fa a saperlo

Un modello supervisionato si valuta in modo diretto: gli si presentano esempi
che non ha mai visto, si conta quante volte risponde correttamente, e quel
conteggio è già la valutazione. Con un modello auto-supervisionato non si può
fare lo stesso, perché di ogni dato il modello produce soltanto una
rappresentazione, e non una risposta da confrontare con quella giusta. Esiste un
punteggio, che misura quanto bene il modello ha risolto il pretesto, ma [questo
punteggio non dice se la rappresentazione sia utile]{.pt-matita}: il pretesto è
un compito che abbiamo inventato noi, e risolverlo bene non è lo scopo
dell'addestramento.

Restano quindi due domande. La prima è che cosa può andare storto senza che il
punteggio del pretesto lo mostri; la seconda è con che cosa si può sostituire
quel punteggio per valutare la rappresentazione.

## Il collasso non è uno solo

Studiando le {doc}`quattro famiglie </AutoSupervisione/famiglie>` abbiamo
chiamato collasso la risposta vuota, cioè la stessa rappresentazione assegnata a
ogni dato. Questa forma si chiama **collasso completo** (*complete collapse*),
ed è facile da riconoscere, perché basta confrontare due rappresentazioni per
accorgersene. Esiste però una forma meno visibile, il **collasso dimensionale**
(*dimensional collapse*), che si è già intravista parlando della riduzione di
ridondanza. Nel collasso dimensionale le rappresentazioni cambiano da un dato
all'altro, ma [occupano soltanto poche delle direzioni disponibili, e il
punteggio del pretesto non segnala il difetto]{.pt-matita}.

`````{tab} Elementare

Torniamo alla scheda di otto caselle con cui si descrive ogni fotografia. Se
tutte le fotografie ricevono la stessa scheda, il guasto si vede subito.

Il collasso dimensionale, che si può chiamare anche parziale, è più difficile da
scoprire. Le schede sono diverse fra loro, e a prima vista tutto funziona;
guardandole tutte insieme, però, ci si accorge che cambiano soltanto in pochi
modi. È come avere otto manopole, sei delle quali sono incollate fra loro: se ne
giri una, girano tutte e sei.

Le manopole che si muovono in modo indipendente sono quindi tre, cioè le due
libere e il blocco delle sei incollate. Tre sono anche le **direzioni** in cui
la scheda può cambiare, cioè i modi indipendenti di cambiarla, e sono meno delle
otto che la scheda prometteva. Il modello non ti inganna, perché le schede sono
davvero diverse; ti dà però meno di quanto sembra.

Per scoprire il difetto si prendono tante schede insieme e si contano le
manopole che si muovono in modo indipendente. Il conto, però, da solo non basta:
otto manopole libere che girano a caso, come un rumore, sono tutte indipendenti
e non descrivono niente.

Il collasso parziale può colpire anche i metodi che giocano con i rivali, quelli
che devono ritrovare il gemello in mezzo a molte foto diverse. È un difetto
insidioso, perché il punteggio del pretesto può essere ottimo lo stesso. Se il
gioco che abbiamo dato al modello si vince con tre direzioni, il modello non ha
nessun motivo di usarne otto. Il collasso emerge solo più tardi, quando si vuole
usare la scheda per un compito diverso da quello dell'addestramento, e si
scopre che le direzioni mancanti erano proprio quelle che servivano.

Contro il collasso dimensionale serve la regola della varietà, quella che chiede
alle otto caselle di dire otto cose diverse, e la regola va formulata nel modo
giusto. Non basta pretendere che ogni casella cambi abbastanza da una foto
all'altra, perché due caselle incollate fra loro cambiano tutte e due, e
superano il controllo. Per scoprirle serve un controllo diverso, che guardi le
caselle a due a due e assegni una penalità a ogni coppia che dice la stessa
cosa.

`````

`````{tab} Superiore

Si distinguono due regimi di collasso. Il primo, il collasso completo, è la
soluzione costante $f_\theta(\mathbf{x}) = \mathbf{c}$ per ogni $\mathbf{x}$, in
cui la rappresentazione non porta alcuna informazione sull'ingresso. È il minimo
banale che i metodi delle quattro famiglie sono costruiti per escludere.

Il secondo, il collasso dimensionale, è più sottile: le rappresentazioni non
sono costanti, ma occupano un sottospazio di dimensione $r \ll D$ dello spazio
$\mathbb{R}^D$ a cui appartengono. La descrizione del fenomeno, e il nome, si
devono a Tianyu Hua e colleghi, che lo osservano nei metodi senza negativi
accanto al collasso completo {cite}`hua2021feature`. Il collasso dimensionale si
diagnostica sullo spettro della matrice di covarianza delle rappresentazioni: se
gli autovalori decadono bruscamente e solo $r$ di essi sono sensibilmente
diversi da zero, le direzioni effettivamente usate sono $r$.

Una misura riassuntiva del fenomeno è la **dimensione effettiva**, definita per
esempio come $\big(\sum_i \lambda_i\big)^2 / \sum_i \lambda_i^2$, dove
$\lambda_i$ sono gli autovalori. La dimensione effettiva vale $D$ se lo spettro
è piatto, cioè se gli autovalori sono tutti uguali, e si riduce drasticamente se
lo spettro è concentrato su pochi autovalori.

Una variante entropica, il **rango effettivo** (*effective rank*), è diventata
uno strumento per selezionare i modelli senza ricorrere alle etichette. RankMe
calcola $\exp\big(-\sum_k p_k \log p_k\big)$ con $p_k = \varsigma_k / \sum_l
\varsigma_l + \varepsilon$, dove $\varsigma_k$ sono i valori singolari della
matrice delle rappresentazioni e $\varepsilon$ è una piccola costante (con la
quale i $p_k$ sommano a uno solo approssimativamente). Gli autori mostrano che,
confrontando esecuzioni diverse dello stesso metodo a incorporamento congiunto,
questo valore segue da vicino la prestazione a valle, tanto da poter servire a
scegliere gli iperparametri senza etichette {cite}`garrido2023rankme`.

Gli stessi autori ne indicano anche i limiti. Un rango alto è una condizione
necessaria e non sufficiente perché la rappresentazione sia utile. Basta
pensare a un rumore casuale, che ha rango pieno e non serve a niente. Il
valore, avvertono ancora gli autori, va poi confrontato solo fra esecuzioni
dello stesso metodo, perché il rango non è l'unico fattore che determina la
prestazione.

I due indici, d'altra parte, non vanno confrontati fra loro. Il motivo è che,
per una matrice delle rappresentazioni $\mathbf{Z}$ centrata, gli autovalori
della covarianza e i valori singolari sono legati dalla relazione
$\lambda_k = \varsigma_k^2/(N-1)$. La dimensione effettiva si calcola quindi
sullo spettro dei $\lambda_k$, mentre RankMe si calcola su quello delle loro
radici, che è più piatto; sullo stesso spettro, RankMe dà sempre un numero
almeno pari a quello della dimensione effettiva.

Il collasso dimensionale colpisce anche i metodi contrastivi, nonostante i
negativi. Li Jing e colleghi mostrano che anche in questi metodi il collasso
nasce da due fattori: le trasformazioni forti lungo alcune direzioni e la
regolarizzazione implicita che spinge la discesa del gradiente verso soluzioni
di rango basso {cite}`jing2022understanding`.

In pratica, la perdita del pretesto non rileva il collasso dimensionale, perché
un obiettivo risolvibile in $r$ direzioni non ha alcun incentivo a usarne $D$.
Per questo la famiglia della riduzione di ridondanza scrive nella perdita più di
un vincolo. Uno spettro concentrato corrisponde a una covarianza di rango
deficiente, cioè a coordinate fortemente dipendenti fra loro. Una condizione
imposta coordinata per coordinata non basta a escluderlo: il termine di
varianza di VICReg mantiene la deviazione standard di ogni coordinata sopra una
soglia, ma due coordinate identiche la superano entrambe pur portando una
direzione sola.

La riduzione di ridondanza usa quindi due tipi di vincolo, uno per ciascun
collasso. I termini che considerano le coppie di coordinate contrastano il
regime dimensionale: sono gli elementi fuori dalla diagonale della
cross-correlazione di Barlow Twins e il termine di covarianza di VICReg. Gli
altri due termini, la varianza e la diagonale, escludono il regime
costante.

`````

## Che cosa garantisce davvero il punteggio dei metodi contrastivi

Sui metodi contrastivi circola un'interpretazione elegante, che però è vera
solo a metà.

La perdita con cui si addestrano questi metodi si chiama **InfoNCE**
{cite}`oord2018representation`, e il suo nome dice già a quale grandezza la si
vuole legare: all’**informazione mutua** (*mutual information*) fra le due
viste, cioè a quanto diminuisce l'incertezza su una vista quando si conosce
l'altra. L'informazione mutua è la differenza fra l'incertezza che si aveva
prima e quella che resta dopo, e si misura con l'entropia, introdotta in
{doc}`Teoria dell'informazione </Matematica/teoria-informazione>`. Secondo
questa interpretazione, rendere piccola la perdita equivale a rendere grande
l'informazione mutua; se le cose stessero soltanto così, avremmo una
spiegazione limpida del perché questi metodi funzionano.

`````{tab} Elementare

Il legame fra la perdita e l'informazione mutua c'è, ma ha un tetto, e il tetto
dipende da un fattore che non ha niente a che vedere con quanto il modello ha
capito: il numero dei rivali presenti nel gruppo.

Il compito è ritrovare il gemello in mezzo a un gruppo di candidati. Anche se il
modello ci riesce sempre, ha dimostrato soltanto di saper scegliere fra quei
candidati, cioè di sapere quanto basta per vincere quel gioco e niente di più.
Se ad esempio i candidati sono otto, il massimo che il gioco può certificare è
la capacità di distinguere fra otto possibilità, per la quale bastano tre
domande a cui si risponde sì o no, cioè tre bit. Se il modello sapesse mille
volte tanto, il gioco non se ne accorgerebbe, perché non ha altre domande da
fare.

Con un modello che indovina sempre, cioè che gioca al meglio delle sue
possibilità, ciò che il gioco può certificare cresce con il numero dei rivali,
e oltre quel tetto non va: con mille candidati, invece di otto, si sale da tre
bit a una decina. Allargare il gruppo alza il tetto ma richiede più calcolo. In
questi metodi i gruppi sono davvero enormi, ma che servano così tanti rivali lo
ha mostrato la pratica, e il tetto da solo non lo spiega. Un tetto della stessa
forma non riguarda solo questo gioco. Lo incontra chiunque voglia dimostrare, a
partire da un numero limitato di esempi, quanto due cose dicono l'una
dell'altra, e anche quel tetto cresce con il numero degli esempi, ma
lentamente.

Se il segreto stesse nell'informazione, i metodi che non giocano affatto a quel
gioco dovrebbero dare risultati scadenti. Invece funzionano benissimo. Far
indovinare a una rete che cosa dice l'altra, o chiedere che le otto caselle
dicano otto cose diverse, sono metodi che non parlano mai di informazione,
eppure le schede che producono sono ottime. Quello che i metodi riusciti hanno
in comune è un'altra coppia di requisiti: la stessa risposta pretesa sulle due
viste della stessa foto, e una regola che impedisce la risposta vuota.

`````

`````{tab} Superiore

La perdita è una cross-entropia a $K$ classi in cui la classe giusta è il
positivo. Indichiamo con $\mathbf{y}_1$ il positivo di $\mathbf{x}$ e con
$\mathbf{y}_2, \dots, \mathbf{y}_K$ i negativi, estratti indipendentemente dalla
distribuzione marginale. La perdita è allora

$$
\mathcal{L}_{\text{NCE}} \;=\; -\,\mathbb{E}\left[\log
\frac{e^{f(\mathbf{x}, \mathbf{y}_1)}}{\sum_{j=1}^{K} e^{f(\mathbf{x}, \mathbf{y}_j)}}
\right],
$$

dove $f$ è il **critico** (*critic*), cioè il punteggio di compatibilità fra due
viste (nei metodi a due viste, la similarità coseno divisa per la temperatura).
Qui $K$ conta i candidati, come
nell’{doc}`apertura </AutoSupervisione/overview>` contava le possibilità di una
scelta, mentre gli esempi del batch sono $N$, come nella descrizione delle
quattro famiglie. La relazione con l'informazione mutua
è un limite inferiore, valido per qualunque critico:

$$
I(\mathbf{x}; \mathbf{y}) \;\ge\; \log K - \mathcal{L}_{\text{NCE}},
$$

come mostrano van den Oord e colleghi {cite}`oord2018representation` e, in
forma rigorosa, Ben Poole e colleghi {cite}`poole2019variational`. Il critico
che rende il limite più stretto è il logaritmo del rapporto di densità,
$f^*(\mathbf{x}, \mathbf{y}) = \log\big(p(\mathbf{y} \mid \mathbf{x}) /
p(\mathbf{y})\big)$, a meno di una funzione della sola $\mathbf{x}$; con questo
critico il limite tende a $I$ quando $K$ cresce.

La disuguaglianza, però, è saturata da $\log K$. La perdita non è mai negativa,
quindi anche con $\mathcal{L}_{\text{NCE}} = 0$ la quantità certificata non
supera $\log K$. Finché $\log K$ resta sopra $I$, il limite può essere stretto;
se invece l'informazione mutua vera è molto maggiore, come accade fra due viste
della stessa immagine ad alta risoluzione, il limite resta vero ma non dice più
niente di utile. Tutto questo, inoltre, presuppone negativi indipendenti: con
negativi che dipendono fra loro, il legame con l'informazione mutua può svanire
{cite}`tschannen2020mutual`.

Ne seguono due conseguenze distinte. La prima è tecnica: il numero $K$ dei
candidati, e con esso il batch da cui si estraggono, entra nella *garanzia* e
non solo nel costo. Che in pratica servano molti candidati (batch enormi in
SimCLR, una coda in MoCo) resta però un dato empirico, che il limite da solo non
spiega. La seconda conseguenza riguarda l'interpretazione, ed è la più
importante: la massimizzazione dell'informazione mutua non può essere la
spiegazione del successo di questi metodi.

Due risultati lo mostrano direttamente. Michael Tschannen e colleghi
considerano encoder invertibili, che per costruzione conservano tutta
l'informazione mutua, e osservano che la qualità delle rappresentazioni cambia
comunque durante l'addestramento. Mostrano anche che, a parità di valore del
limite, la qualità dipende dall'architettura dell'encoder, e che limiti più
stretti, ottenuti con critici di capacità maggiore, possono dare
rappresentazioni peggiori di limiti più larghi ottenuti con critici semplici
{cite}`tschannen2020mutual`. Sul piano teorico, David McAllester e Karl Stratos
dimostrano che nessun limite inferiore sull'informazione mutua, valido con alta
confidenza e senza ipotesi sulla distribuzione, può superare l'ordine di
$\log M$ se lo si stima da $M$ campioni {cite}`mcallester2020formal`. Il
risultato vale per qualunque stimatore: da $M$ esempi non si certifica più
dell'ordine di $\log M$, e il tetto $\log K$ dell'InfoNCE, con $K \le M$, ne è
un caso più stretto.

Il quadro si completa con la distillazione asimmetrica e la riduzione di
ridondanza, che funzionano senza stimare $I$ in alcun modo. I metodi riusciti
hanno quindi in comune un'invarianza imposta, insieme a un meccanismo che vieta
la risposta vuota, e non una quantità informativa massimizzata. Per la perdita
contrastiva questa coppia ha anche una forma esplicita. Al crescere del numero
dei negativi, l'InfoNCE ottimizza due proprietà: l’**allineamento**
(*alignment*) delle viste di uno stesso dato e l’**uniformità** (*uniformity*)
delle rappresentazioni normalizzate sulla sfera. Due misure costruite su queste
proprietà seguono da vicino la prestazione a valle
{cite}`wang2020understanding`.

`````

```python
import math
import torch

torch.manual_seed(0)

# Un caso in cui le due viste si corrispondono PERFETTAMENTE: l'informazione
# che l'una porta sull'altra e' tutta quella che c'e', e non e' poca.
# Domanda: quanta ne puo' certificare la InfoNCE, al meglio delle sue
# possibilita'?

def infonce_al_meglio(k, d=64):
    """Loss InfoNCE con un critico PERFETTO fra k candidati, e il suo limite.

    k e' il numero di candidati fra cui il gioco chiede di scegliere, non la
    dimensione del batch: in NT-Xent un batch di N immagini ne mette 2N-1.
    """
    z = torch.nn.functional.normalize(torch.randn(k, d), dim=1)
    sim = (z @ z.t()) / 0.01           # temperatura bassissima: critico ideale
    perdita = torch.nn.functional.cross_entropy(sim, torch.arange(k)).item()
    # I(x; y) >= log K - L   (van den Oord e colleghi), qui in bit
    return perdita, (math.log(k) - perdita) / math.log(2)

print(f"{'candidati':>18s} {'perdita':>10s} "
      f"{'bit certificati':>18s} {'log2(K)':>10s}")
for k in (8, 64, 512, 4096):
    perdita, bit = infonce_al_meglio(k)
    print(f"{k:>18d} {perdita:>10.4f} {bit:>18.2f} {math.log2(k):>10.2f}")
```

```text
         candidati    perdita    bit certificati    log2(K)
                 8     0.0000               3.00       3.00
                64     0.0000               6.00       6.00
               512     0.0000               9.00       9.00
              4096     0.0000              12.00      12.00
```

Le due colonne di destra coincidono riga per riga: con un critico perfetto, cioè
un punteggio che riconosce sempre il positivo, la perdita è nulla e i bit
certificati sono $\log_2 K$, dove $K$ è il numero dei candidati.

Applichiamo lo stesso calcolo a SimCLR {cite}`chen2020simple`, presentato in
{doc}`Imparare a vedere senza etichette </VisioneArtificiale/senza-etichette>`.
Un batch da $N = 4096$ immagini produce $2N$ viste, e per ciascuna vista i
candidati sono le altre $2N - 1$, cioè $K = 8191$. Il tetto è allora di tredici
bit. In SimCLR, però, i negativi provengono a coppie dalla stessa immagine,
quindi non sono indipendenti come il limite richiederebbe, e per questo $8191$
dà l'ordine di grandezza del tetto più che il suo valore esatto.

Nel lavoro originale un batch così grande richiede fino a centoventotto core di
calcolo specializzati, e garantisce tredici bit, contro i dieci di un'etichetta
scelta fra mille classi: è il primo dei casi calcolati nell’{doc}`apertura del
capitolo </AutoSupervisione/overview>`. Le due grandezze sono diverse, perché la
prima è l'informazione fra due viste e la seconda quella di un bersaglio, ma
sono dello stesso ordine. Eppure è fuori discussione che quei modelli imparino
molto più di quanto il limite garantisce. [Quel limite, dunque, non spiega che
cosa imparano]{.pt-matita}.

## Con che cosa si sostituisce il punteggio

Resta la seconda domanda, cioè come si possa misurare se la rappresentazione è
buona.

Lo strumento standard, già presentato in {doc}`Imparare a vedere senza
etichette </VisioneArtificiale/senza-etichette>`, è il sondaggio lineare: si
congela l'encoder, gli si affianca un classificatore lineare, così semplice da
non poter aggiungere niente di suo, e si misura l'accuratezza dell'insieme su un
compito di classificazione. Se un classificatore così semplice ottiene buoni
risultati, il merito è della rappresentazione.

Il sondaggio lineare, però, non vede tutto, e i suoi limiti sono la cosa che si
dimentica più spesso.

`````{tab} Elementare

Il sondaggio lineare è un esame: si blocca il modello e gli si affianca un
giudice semplicissimo, che promuove solo ciò che si può separare con una linea
dritta. Una scheda potrebbe contenere tutto quello che serve, ma scritto in una
forma più contorta, e quell'esame la boccerebbe lo stesso: il suo esito, quindi,
è una misura e non un giudizio definitivo.

C'è poi un difetto che non riguarda lo strumento, ma il modo in cui lo si usa:
l'esame si fa quasi sempre sulla stessa domanda, cioè «che oggetto c'è in questa
foto». È una domanda sola, e una scheda può rispondere benissimo a quella ed
essere inservibile per tutte le altre. Conta anche come si svolge l'esame, cioè
da quale punto della rete si prende la scheda e quanti esempi con la risposta
giusta si danno al giudice per imparare. Due esami svolti in modo diverso non si
possono confrontare.

Accanto a quell'esame se ne usano altri due, poco costosi, che dicono cose
diverse fra loro. Il primo non impara niente: cerca a quali schede già viste
somiglia quella nuova e ripete la risposta delle sue vicine, senza aggiustare un
solo numero. Il secondo non fa nessuna domanda: conta quante caselle della
scheda dicono qualcosa che le altre non dicono già, e se sono poche il collasso
si vede subito, senza aspettare che lo riveli un compito vero.

La prova più importante, e anche la più costosa, è un'altra: cambiare compito.
Si prende la scheda e la si usa come base per un compito che non somiglia
all'esame, come dire *dove* si trovano le cose invece che *che cosa* sono. È in
questa prova che si scoprono i modelli che avevano imparato a rispondere bene a
una domanda sola. La prova è quella giusta perché simula in anticipo l'uso per
cui la scheda è stata costruita: non risolvere il pretesto, ma fare da punto di
partenza utile per compiti che, durante l'addestramento, non si conoscevano
nemmeno.

`````

`````{tab} Superiore

Il sondaggio lineare misura la separabilità lineare delle classi nello spazio
delle rappresentazioni. Questa grandezza presuppone un'ipotesi su come la
rappresentazione verrà utilizzata, e non quantifica l'informazione che la
rappresentazione contiene. Per questo la si integra di solito con altre tre
valutazioni.

La prima è la classificazione con i $k$ vicini più prossimi, che non addestra
alcun parametro e quindi non può nemmeno compensare una geometria sfavorevole.
È una sonda ancora più semplice del classificatore lineare, e proprio per
questo fornisce un'informazione di tipo diverso.

La seconda comprende le misure che esaminano la geometria delle
rappresentazioni invece della prestazione: lo spettro della covarianza e la
dimensione effettiva, che diagnosticano il collasso dimensionale prima che si
manifesti come un calo delle prestazioni a valle.

La terza, e la più severa, è il trasferimento a compiti strutturalmente
diversi. Il rilevamento e la segmentazione richiedono una rappresentazione che
resti informativa regione per regione, mentre la classificazione premia un
riassunto globale. Un encoder può quindi eccellere sotto sonda lineare e
comportarsi male come dorsale di un rilevatore. Questo scarto non va trattato
come un incidente, perché indica che il pretesto ha selezionato un tipo di
informazione e non un altro. Le sonde possono perfino ordinare gli stessi
metodi in modo opposto: il MAE sta sotto i metodi contrastivi con la sonda
lineare e sopra di loro dopo la rifinitura completa {cite}`he2022masked`.

Anche il protocollo della sonda fa parte del risultato: lo strato da cui si
leggono le rappresentazioni, la regolarizzazione e le trasformazioni usate per
addestrare la sonda, il numero di esempi etichettati che le si forniscono.
Quanto allo strato, nei modelli generativi il migliore sta a metà rete: le sonde
di iGPT {cite}`chen2020generative` lo cercano strato per strato, e scegliere
l'ultimo strato fa perdere più di due punti su CIFAR-10. Un confronto che non
dichiara questi elementi non si può riprodurre.

Vale infine la regola di metodo già enunciata in {doc}`Imparare a vedere senza
etichette </VisioneArtificiale/senza-etichette>`: nessuna misura, da sola,
risolve la questione, e un confronto fra metodi condotto con una sola sonda e
su un solo dataset misura la sonda tanto quanto i metodi.

`````

Le due domande, che cosa può andare storto e con che cosa si sostituisce il
punteggio, hanno la stessa risposta: [non esiste un punteggio
unico]{.pt-matita}. Il collasso si riconosce dalla forma che assumono, tutte
insieme, le rappresentazioni di un batch, e non dal punteggio del pretesto; la
qualità di una rappresentazione si vede solo usandola per un compito diverso da
quello dell'addestramento. Misure riassuntive come il rango effettivo aiutano a
confrontare esecuzioni dello stesso metodo, ma nessuna sostituisce la prova sui
compiti a valle: il pretesto esiste proprio perché, durante l'addestramento, il
compito vero non è disponibile.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il collasso ha due forme. Quella completa, in cui tutte le schede sono
  uguali, si vede subito. Quella parziale, detta dimensionale, è insidiosa: le
  schede sono diverse, ma variano solo lungo poche direzioni, come otto
  manopole di cui sei sono incollate fra loro. Il punteggio del gioco non la
  rivela, perché se il gioco si vince con tre direzioni, tre direzioni bastano.
- Contro la seconda forma non basta chiedere che ogni casella si muova, perché
  due caselle incollate fra loro si muovono tutte e due e superano il
  controllo. Serve una richiesta sulle coppie di caselle, che assegni una
  penalità a ogni coppia che dice la stessa cosa.
- Si dice spesso che i metodi contrastivi funzionano perché «massimizzano
  l'informazione». Il legame con l'informazione c'è, ma ha un tetto, e il tetto
  dipende da quanti rivali ci sono nel gruppo, non da quanto il modello ha
  capito. Con un modello che indovina sempre, un gruppo di ottomila candidati
  certifica la capacità di scegliere fra ottomila possibilità e nient'altro:
  sono tredici bit, appena più dei dieci che porta una parola scelta fra mille.
- Per questo l'informazione non può essere la spiegazione: metodi che non
  parlano affatto di informazione funzionano benissimo lo stesso.
- Per misurare si usa il sondaggio lineare: si blocca il modello e gli si
  affianca un giudice troppo semplice per aggiungere qualcosa di suo, così che,
  se l'esame riesce, il merito sia delle schede. Il sondaggio, però, promuove
  solo ciò che si separa con una linea dritta, e si fa quasi sempre sulla
  stessa domanda.
- Accanto al sondaggio lineare si usano due prove poco costose: ripetere la
  risposta delle schede già viste che somigliano a quella nuova, senza
  imparare niente, e contare quante caselle dicono qualcosa che le altre non
  dicono già. La prova più importante è cambiare compito, perché simula in
  anticipo l'uso per cui la scheda è stata costruita. Nessuna di queste prove,
  da sola, risolve la questione.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Collasso completo: $f_\theta(\mathbf{x}) = \mathbf{c}$. Collasso
  dimensionale {cite}`hua2021feature`: le rappresentazioni occupano un
  sottospazio di dimensione $r \ll D$, e il fenomeno si presenta anche nei
  metodi contrastivi {cite}`jing2022understanding`. Il collasso dimensionale si
  diagnostica sullo spettro della covarianza (o con la dimensione effettiva
  $(\sum_i \lambda_i)^2 / \sum_i \lambda_i^2$), e la perdita del pretesto non
  lo rileva, perché un obiettivo risolvibile in $r$ direzioni non ne richiede
  $D$. RankMe {cite}`garrido2023rankme` è un rango effettivo entropico
  calcolato sui valori singolari: un rango alto è condizione necessaria e non
  sufficiente, e il valore va usato solo fra esecuzioni dello stesso metodo.
- I termini che considerano le coppie di coordinate, cioè gli elementi fuori
  dalla diagonale della cross-correlazione di Barlow Twins e il termine di
  covarianza di VICReg, contrastano il regime dimensionale; la varianza e la
  diagonale escludono il regime costante. Una condizione imposta coordinata per
  coordinata non basta: due coordinate identiche superano entrambe la soglia
  sulla deviazione standard, ma insieme portano una direzione sola.
- InfoNCE e informazione mutua: la perdita è una cross-entropia a $K$ classi
  con il positivo come classe giusta, e con negativi estratti indipendentemente
  dalla marginale vale
  $I(\mathbf{x};\mathbf{y}) \ge \log K - \mathcal{L}_{\text{NCE}}$
  per ogni critico {cite}`oord2018representation` {cite}`poole2019variational`.
  Poiché la perdita non è negativa, il limite è saturato da $\log K$, dove $K$
  è il numero di candidati. In SimCLR un batch da $N = 4096$ immagini dà
  $K = 2N-1 = 8191$ candidati per vista, cioè circa $13$ bit con un critico
  perfetto (i negativi non sono indipendenti, quindi il valore è un ordine di
  grandezza), mentre l'informazione vera fra due viste è molto maggiore.
  Tredici bit sono appena più dei dieci di un'etichetta su mille classi, e la
  garanzia è quindi debolissima. La dimensione del batch entra nella garanzia,
  non solo nel costo, e nessun limite inferiore senza ipotesi sulla
  distribuzione, stimato da $M$ campioni, supera l'ordine di $\log M$
  {cite}`mcallester2020formal`.
- Conseguenza interpretativa: la massimizzazione dell'informazione mutua non
  spiega il successo di questi metodi, perché la distillazione asimmetrica e la
  riduzione di ridondanza funzionano senza stimarla. Ciò che i metodi riusciti
  hanno in comune è un'invarianza imposta insieme al divieto della soluzione
  degenere.
- Valutazione: il sondaggio lineare misura la separabilità lineare e non
  l'informazione; il $k$-NN fa da sonda senza parametri; lo spettro della
  covarianza descrive la geometria; il trasferimento a compiti strutturalmente
  diversi è la prova più severa, perché rilevamento e segmentazione richiedono
  informazione localizzata, mentre la classificazione premia un riassunto
  globale. Il protocollo della sonda (strato, regolarizzazione, trasformazioni,
  esempi etichettati) fa parte del risultato.
```

`````

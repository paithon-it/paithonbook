---
titolo_ricerca: "Apprendimento multi-compito: una rete, più compiti"
descrizione: "Come una rete impara più compiti insieme: un tronco condiviso e
  teste separate, perché un compito in più può frenare l'overfitting e quando fa
  danno."
---
# Una rete, molti compiti: l'apprendimento multi-compito

Chi ha studiato il latino racconta spesso di aver capito meglio anche
l'italiano. Le due lingue poggiano sulla stessa grammatica di fondo, e la
fatica di imparare le declinazioni latine costringe a riconoscere regole che in
italiano si usavano senza accorgersene. Imparare insieme due cose imparentate
non raddoppia la fatica, e a volte la riduce rispetto a impararne una sola.

Le reti delle {doc}`architetture storiche <architetture-storiche>` imparavano
un solo compito ciascuna: classificare le fotografie di ImageNet, e nient'altro.
L'idea che anche a una rete neurale convenga imparare più compiti insieme
risale a Rich Caruana e al suo lavoro del 1997, intitolato semplicemente
*Multitask Learning* {cite}`caruana1997multitask`.

Nell’**apprendimento multi-compito** (*multi-task learning*) si addestra una
rete su più compiti collegati, tutti nello stesso momento. I compiti partono
dallo stesso lavoro preliminare: la rete calcola una volta sola dei numeri
intermedi, comuni a tutti, e da questi ciascun compito ricava la sua risposta.
L'insieme di questi numeri prende il nome di **rappresentazione condivisa**. Se
i compiti sono collegati, quello che interessa di più, il compito principale,
*generalizza* meglio, cioè sbaglia meno su esempi che non ha mai visto. Il
guadagno viene dall'informazione che il compito in più porta a quello
principale, più che dal risparmio di memoria che si ottiene calcolando quei
numeri una volta sola.

La tecnica è molto diffusa, anche se quasi mai la si chiama per nome. Un
rilevatore di oggetti, ad esempio, dice nello stesso momento che cosa c'è nella
foto e in quale punto si trova, cioè la categoria dell'oggetto e le quattro
coordinate del riquadro che lo racchiude: risolve due compiti con una rete
sola. Lo stesso vale per la rete che, da una sola fotografia di una strada,
stima per ogni pixel quanto è lontano e a quale oggetto appartiene, e per il
sistema di raccomandazione che stima insieme la probabilità che tu clicchi su
un prodotto e quella che tu lo compri. Nella raccomandazione la seconda
informazione è preziosa ma rara, perché gli acquisti sono molto meno numerosi
dei clic: qui il compito che ha molti esempi aiuta quello che ne ha pochi.

## Un tronco, tante teste

Prima di chiederci perché il metodo funziona, vediamo com'è fatta una rete che
risolve più compiti.

`````{tab} Elementare

La struttura è semplice da disegnare. In basso c'è un **tronco** condiviso,
che elabora l'ingresso; in cima ci sono tante **teste** quante sono le cose da
predire, una per ogni compito. Il tronco svolge il lavoro comune, fatto una
volta sola e utile a tutti i compiti, e ciò che produce è la rappresentazione
condivisa. Ogni testa usa poi questa rappresentazione per dare la risposta del
proprio compito.

Una rete fatta così somiglia a un ufficio. C'è un archivio comune, dove i
documenti vengono letti e ordinati una volta sola, e ci sono gli sportelli
specializzati, ciascuno dei quali ricava da quello stesso archivio una risposta
diversa. Così nessuno deve rileggere i documenti da capo per ogni domanda.

Gli sportelli sono tanti, ma l'errore da ridurre è uno solo. A fine giornata
non si giudica uno sportello per volta: si sommano gli errori di tutti, e ne
esce un numero unico, che si cerca di far scendere correggendo insieme
l'archivio e gli sportelli. Nel fare la somma bisogna decidere quanto conta
ciascuno sportello, e questa è la scelta più delicata di tutte.

Questa struttura non è l'unica possibile, perché a volte i compiti sono
imparentati, ma non abbastanza da poter condividere tutto. In questi casi si
tengono due reti separate, ciascuna con il suo lavoro, e si chiede soltanto
che non si allontanino troppo l'una dall'altra.

Due reti sono vicine quando i numeri al loro interno sono simili. In concreto,
alla fine di ogni passo si misura quanto i pesi di una rete differiscono da
quelli dell'altra, e all'errore si aggiunge una multa, tanto più alta quanto
più la differenza è grande. È come avere due uffici distinti che però tengono
allineate le procedure. Questa soluzione occupa più memoria, perché le reti
sono due, ma non obbliga due compiti diversi a usare esattamente lo stesso
archivio.

Nella pratica [si sceglie quasi sempre una via di mezzo: la parte bassa della
rete è condivisa, quella alta è separata]{.pt-matita}. Negli strati bassi una
rete impara cose generiche, come i bordi, le forme o la struttura della frase,
che servono a qualunque compito; negli strati alti impara cose specifiche del
singolo compito, ed è giusto che queste restino separate.

I compiti si possono anche imparare uno alla volta, invece che tutti insieme.
Anche così si arriva in fondo, ma con un rischio che l'altra strada non corre:
mentre impara il secondo compito, l'ufficio riordina l'archivio nel modo che
conviene a questo e dimentica il primo, perché nessuno gliene chiede più conto.
Se invece i compiti si imparano insieme, il primo resta ogni giorno dentro
l'errore da ridurre, e l'ufficio non può trascurarlo.

`````

`````{tab} Superiore

La forma standard è la **condivisione dura** (*hard parameter sharing*): un
tronco $g_\phi$ comune e $T$ teste $h_{\theta_t}$, addestrati insieme
minimizzando una somma pesata delle loss dei singoli compiti

$$
\mathcal{L} = \sum_{t=1}^{T} \lambda_t \,
\mathcal{L}_t\big(h_{\theta_t}(g_\phi(\mathbf{x})),\, y_t\big).
$$

Qui $\mathbf{x}$ è l'esempio in ingresso, $\phi$ sono i parametri del tronco
condiviso e $\theta_t$ quelli della testa del compito $t$; $y_t$ è l'etichetta
di quel compito, $\mathcal{L}_t$ la sua loss e $\lambda_t > 0$ il peso con
cui quella loss entra nella somma. La scelta di questi pesi è il punto più
delicato del metodo.

L'alternativa è la **condivisione morbida** (*soft sharing*). Si usano $T$ reti
separate, ciascuna con i propri parametri, e le si lega con un termine di
regolarizzazione che ne penalizza la distanza, per esempio
$\sum_{t \neq s} \lVert \psi_t - \psi_s \rVert_2^2$, dove $\psi_t$ indica tutti
i parametri della rete del compito $t$. Serve un simbolo nuovo perché qui non
c'è un tronco condiviso, quindi la $\phi$ della condivisione dura non avrebbe
un ruolo.

Questa forma richiede $T$ volte i parametri, ma non impone una rappresentazione
unica, e per questo la si usa quando i compiti sono affini ma non
sovrapponibili. Ha inoltre un iperparametro continuo, la forza $\mu$ con cui
la penalità entra nella loss. Con $\mu = 0$ le reti sono indipendenti; per
$\mu \to \infty$ i parametri penalizzati diventano uguali. Se la penalità
esclude gli strati d'uscita, nel limite si ritrova quindi la condivisione
dura.

[Le forme miste condividono gli strati bassi e lasciano separati quelli
alti]{.pt-matita}, e sono quasi sempre la scelta adottata in pratica. La
ragione è quella vista nella {doc}`sezione sulle rappresentazioni gerarchiche
<overview>`: le feature generiche si formano negli strati bassi e quelle
specifiche negli strati alti. Il punto in cui separare le teste dipende quindi
da quanto in alto arriva la parentela fra i compiti.

Il *transfer learning*, incontrato nella stessa sezione sulle
rappresentazioni gerarchiche, applica lo stesso schema distribuendolo nel
tempo: lì i compiti si affrontano in sequenza (si pre-addestra la rete su uno e
la si rifinisce sull'altro), qui in parallelo. La differenza pratica è che la
rete addestrata in sequenza può dimenticare il primo compito mentre impara il
secondo, e quella addestrata in parallelo no, perché il primo compito resta
nella loss.

`````

```{figure} ../figures/multi-compito-tronco-teste.svg
:name: fig-multi-compito-forme
:alt: "Tre modi di far imparare più compiti a una rete, affiancati. A sinistra, «un tronco, tante teste»: dall'ingresso sale un unico blocco condiviso e da lì partono tre frecce verso tre teste, una per compito. Al centro, «due reti tenute vicine»: due colonne separate, ciascuna con il proprio ingresso e la propria testa, collegate da tre frecce tratteggiate a doppia punta, la penalità che impedisce loro di allontanarsi. A destra, «condiviso sotto, separato sopra»: un tronco comune in basso che si biforca a metà in due rami distinti, ciascuno con la sua testa."
:width: 96%

Le tre forme, affiancate, differiscono per il punto in cui passa il confine fra
il lavoro comune e il lavoro separato di ciascun compito: in cima nel primo
disegno, in nessun punto nel secondo (le due reti non condividono niente), a
metà altezza nel terzo.
```

Le tre forme della {numref}`fig-multi-compito-forme` sono tre risposte alla
stessa domanda: fino a quale altezza della rete i compiti si somigliano. La
prima assume che si somiglino fino in cima, e dà risultati peggiori se
l'ipotesi è sbagliata. La seconda non fa nessuna ipotesi, ma richiede il doppio
dei parametri da imparare. Un iperparametro, la forza della penalità che tiene
vicine le due reti, decide quanto si somiglino: più lo si alza, più le reti si
somigliano. La terza sceglie l'altezza a cui separare i compiti.

## Perché funziona: il compito in più fa da freno

Che l'apprendimento multi-compito funzioni è un fatto sperimentale noto da
quasi trent'anni. Le ragioni però sono più di una e vanno distinte, perché
ciascuna dice qualcosa di diverso su quando ci si può aspettare un guadagno e
quando no.

`````{tab} Elementare

Il motivo più evidente è la quantità di segnale, cioè di informazione da cui la
rete impara. Il compito in più porta con sé altre etichette: altre risposte
giuste scritte accanto agli esempi, come «in questa foto c'è un gatto». Le
etichette costano, perché quasi sempre è una persona a doverle scrivere una per
una, e a volte sono semplicemente rare: le persone che comprano un prodotto
sono molte meno di quelle che lo guardano.

Ogni etichetta in più è un'occasione in più per capire com'è fatto l'ingresso.
Il guadagno è massimo quando il compito che ci sta a cuore ha poche etichette e
quello di contorno ne ha tante; se invece del compito principale abbiamo già
esempi in abbondanza, il vantaggio si riduce fino a sparire. C'è anche un
limite: le etichette in più aiutano a ordinare l'archivio comune, ma ogni
sportello deve imparare il proprio mestiere dai propri esempi, e quegli esempi
il compito di contorno non li può sostituire.

Il secondo motivo è più sottile: il compito in più fa da freno. Una rete che
deve risolvere un solo compito trova la soluzione di comodo, ad esempio
appoggiarsi a un dettaglio che negli esempi compare per caso, e sono proprio le
soluzioni di comodo a non generalizzare. [Se la stessa rappresentazione deve
servire anche a un secondo compito, quelle soluzioni non convengono
più]{.pt-matita}, perché al secondo compito non sono d'aiuto, e la rete è
spinta verso soluzioni più generali.

Una spinta di questo tipo si chiama regolarizzazione. Il nome indica qualunque
accorgimento che restringe le strade che la rete può prendere, e la costringe
così a una risposta valida in generale, invece che a una risposta perfetta sui
soli esempi già visti. Il freno è utile quando gli esempi sono pochi e la rete
è libera di inventarsi qualunque cosa. Quando gli esempi abbondano, le
soluzioni di comodo sono già poche, e il compito in più, invece di aiutare, può
cominciare a ostacolare: la rappresentazione comune deve accontentare due
compiti, e il secondo le toglie spazio.

Il terzo motivo riguarda l’attenzione, nel senso comune della parola: certi
compiti indicano alla rete dove guardare. Se per rispondere alla seconda
domanda serve un dettaglio che per la prima sembrava trascurabile, la rete
impara comunque a rappresentarlo, e può scoprire che serviva anche alla prima.

`````

`````{tab} Superiore

L'argomento di Caruana è di natura statistica: i segnali di addestramento dei
compiti collegati fanno da **bias induttivo** (*inductive bias*). In generale,
ogni algoritmo di apprendimento ne ha uno: un insieme di presupposti impliciti
che rendono preferibili certe ipotesi rispetto ad altre. Addestrare su più
compiti significa allora cercare un'ipotesi che spieghi *tutti* i compiti
insieme, e questo restringe lo spazio delle soluzioni ammissibili.

Caruana distingue i meccanismi da cui nasce il vantaggio
{cite}`caruana1997multitask`. Il primo è l’*amplificazione statistica dei
dati*: se due compiti usano la stessa feature nascosta e le loro etichette
hanno rumori indipendenti, la rete che li impara insieme stima quella feature
mediando i due rumori, come se disponesse di un campione più grande. Una sua
conseguenza è la *selezione degli attributi*: quando i dati sono pochi e molti
ingressi sono irrilevanti, con due segnali la rete riconosce meglio quali
ingressi contano.

Nell’*eavesdropping* (letteralmente «origliare») una feature facile da
imparare per un compito e difficile per un altro viene appresa grazie al primo
compito e usata dal secondo attraverso lo strato condiviso. Infine c'è il *bias
di rappresentazione*: fra le soluzioni che la discesa del gradiente può
trovare, la rete addestrata su più compiti preferisce quelle che servono a
tutti.

In definitiva, [chiedere alla stessa rappresentazione di servire più compiti
restringe lo spazio delle ipotesi con informazione vera]{.pt-matita}, e agisce
da regolarizzazione: il rumore specifico di ciascun compito si compensa nella
media, mentre la struttura comune sopravvive. Nei termini del compromesso
bias-varianza (trattato nella {doc}`sezione sull'overfitting
</MachineLearning/overfitting-validazione>`) si accetta un po’ di bias in
cambio di una forte riduzione della varianza. Il guadagno è perciò massimo dove
la varianza è alta, cioè quando il compito principale ha pochi dati. Con
dataset abbondanti l'effetto si riduce fino a sparire, e a volte si inverte.

Maurer, Pontil e Romera-Paredes danno a questo argomento una forma
quantitativa {cite}`maurer2016benefit`. Consideriamo $T$ compiti di $m$ esempi
ciascuno, appresi con una rappresentazione condivisa e un predittore per
compito. L'eccesso di rischio medio sui compiti, rispetto alla scelta migliore
nelle stesse classi, è limitato con probabilità almeno $1-\delta$ da tre
termini.

Per classi limitate, il primo termine è dovuto alla rappresentazione condivisa
e va come $O\big(1/\sqrt{mT}\big)$: si ripartisce cioè su tutti gli $mT$
esempi. Il secondo, dovuto ai predittori specifici, va come
$O\big(1/\sqrt{m}\big)$ e non dipende da $T$. Il terzo, di confidenza, va come
$O\big(\sqrt{\ln(1/\delta)/(mT)}\big)$. Ne segue che aggiungere compiti abbassa
il primo termine ma non il secondo, e il guadagno è massimo quando $m$ è
piccolo e la complessità del problema sta nella rappresentazione.

Osserviamo infine che la distinzione fra apprendimento multi-compito e
apprendimento auto-supervisionato è meno netta di quanto sembri. Un compito
inventato apposta perché la rete impari qualcosa, come predire la rotazione di
un'immagine o ricostruire una parte mascherata, è un compito ausiliario a
tutti gli effetti, con il vantaggio che le sue etichette si ricavano dai dati
stessi, senza annotarle a mano.
Le due letterature descrivono lo stesso meccanismo, arrivandoci da due
direzioni diverse.

`````

## Quando invece fa danno

L'apprendimento multi-compito ha però un limite: un compito in più può anche
peggiorare il risultato, e per questo non è una tecnica da usare sempre.

`````{tab} Elementare

Il metodo funziona se i compiti sono imparentati. Se non lo sono, [si
contendono la stessa rappresentazione e ottengono risultati peggiori di quando
erano separati]{.pt-matita}. Studiare il latino aiuta con l'italiano; studiare
il latino nelle settimane prima di una gara di nuoto non aiuta a nuotare, e
toglie ore all'allenamento.

Il danno ha due cause concrete. La prima è che il tronco ha una capacità
limitata: i numeri che può regolare sono tanti ma non infiniti, quindi anche
ciò che riesce a ricordare ha un limite. Ogni parte di questa capacità usata
per un compito che non c'entra viene sottratta al compito che conta. La
seconda causa è più grave: i due compiti possono chiedere al tronco cose
incompatibili, e allora ogni passo che accontenta l'uno scontenta l'altro, e
l'addestramento passa il tempo a oscillare invece di migliorare.

Il rimedio più noto prova ad attenuare questo contrasto. A ogni passo guarda
le correzioni che i due compiti chiedono al tronco, toglie da ciascuna la parte
che va contro l'altra e lascia intatto il resto. Il metodo si chiama
**PCGrad**, dall'inglese *projecting conflicting gradients*, «proiettare i
gradienti in conflitto».

L'idea è semplice e la diagnosi da cui nasce è fondata, ma sull'efficacia della
cura si discute ancora. Chi ha rifatto i confronti su larga scala ha trovato
che la semplice somma dei due errori, purché regolata con gli stessi
accorgimenti che si userebbero per un compito solo (i freni contro l'imparare a
memoria, il passo scelto con cura), ottiene risultati uguali o migliori.

C'è poi un problema più pratico, ma altrettanto insidioso. L'errore da far
scendere è uno solo: si prende quanto la rete sbaglia sul primo compito, si
prende quanto sbaglia sul secondo, e si sommano i due valori.
Quanto deve pesare ciascuno dei due in quella somma? Se un compito misura un
errore in metri e l'altro una probabilità, i loro numeri non sono
paragonabili, e il compito che produce i numeri più grandi finisce per
comandare l'addestramento senza che nessuno lo abbia deciso.

I pesi si possono regolare a mano, per tentativi, oppure si può lasciare che
sia la rete a stabilire quanto fidarsi di ciascun compito, dando un peso minore
ai compiti su cui è molto incerta. Dichiararsi incerta, però, deve comportare
una penalità. Senza penalità, la strada più comoda per la rete sarebbe
dichiararsi incertissima su tutto: darebbe a ogni compito un peso quasi nullo,
e otterrebbe un errore totale vicino a zero senza aver imparato niente.

Per la domanda che viene prima di tutte, «questi due compiti sono
imparentati?», non esiste una formula: si risponde provando.

`````

`````{tab} Superiore

Il rovescio del guadagno si chiama **trasferimento negativo** (*negative
transfer*). Yu e colleghi ne propongono una diagnosi meccanica, i **gradienti
in conflitto** (*conflicting gradients*): i gradienti che due compiti imprimono
ai parametri condivisi [possono avere prodotto scalare negativo, e allora ogni
passo che aiuta l'uno danneggia l'altro]{.pt-matita}. Il metodo **PCGrad**
interviene su questo punto {cite}`yu2020gradient`. Siano
$\mathbf{g}_i = \nabla_\phi \mathcal{L}_i$ i gradienti dei compiti rispetto ai
soli parametri condivisi. Quando $\mathbf{g}_i^\top \mathbf{g}_j < 0$, si
sostituisce $\mathbf{g}_i$ con la sua proiezione sul piano normale a
$\mathbf{g}_j$,

$$
\mathbf{g}_i \leftarrow \mathbf{g}_i - \frac{\mathbf{g}_i^\top \mathbf{g}_j}{\lVert \mathbf{g}_j \rVert^2}\,\mathbf{g}_j ,
$$

e simmetricamente si proietta $\mathbf{g}_j$ rispetto al $\mathbf{g}_i$
originale, prima di sommare i due gradienti. Così si toglie soltanto la
componente distruttiva e si lascia intatto il resto. Con più di due compiti,
ogni gradiente si proietta rispetto agli altri uno alla volta, in ordine
casuale, perché il risultato dipende dall'ordine. Il metodo ha un costo
computazionale: invece di un solo passaggio all'indietro sulla somma delle
loss ne servono $T$, e in memoria occorre conservare $T$ gradienti della
dimensione di $\phi$.

Il beneficio pratico di PCGrad e dei metodi simili è però contestato. Alcuni
confronti su larga scala trovano che la semplice somma delle loss, con pesi
tutti uguali a uno, purché regolarizzata e stabilizzata come si farebbe per un
compito solo, li eguaglia o li supera {cite}`kurin2022defense`; altri trovano
che su compiti di visione e di linguaggio questi metodi non producono guadagni
rispetto all'ottimizzazione ordinaria {cite}`xin2022current`. Il conflitto fra
gradienti resta una buona diagnosi, ma che proiettarli sia la cura è meno certo
di quanto la letteratura che propone questi metodi lasci pensare.

Sulla diagnosi stessa serve una cautela di metodo, perché è facile misurarla
male: il prodotto scalare fra i gradienti va osservato durante l'addestramento
e sui parametri condivisi, non all'inizializzazione. All'inizio le teste sono
casuali e possono assorbire un cambio di segno senza che il tronco ne risenta;
per questo un conflitto reale fra due compiti può non manifestarsi come
coseno negativo.

Resta il problema dei pesi $\lambda_t$, che è insidioso perché le loss di
compiti diversi hanno unità e scale diverse: una cross-entropia e un errore in
metri non sono commensurabili. Inoltre, cercare i pesi a mano
significa esplorare uno spazio a $T-1$ dimensioni, in cui ogni combinazione
provata richiede un addestramento completo.

Kendall, Gal e Cipolla propongono di trattare i pesi come funzione
dell’**incertezza omoschedastica** (*homoscedastic uncertainty*) di ciascun
compito, parametrizzata da un $\sigma_t$ appreso {cite}`kendall2018multi`.
L'incertezza si dice omoschedastica perché $\sigma_t$ dipende dal compito e
non dal singolo esempio, al contrario della regressione eteroschedastica di
{doc}`Da dove viene la loss </RetiNeurali/da-dove-viene-la-loss>`, di cui
riprende però la forma. Se i compiti sono tutti di regressione, la loss
congiunta è

$$
\mathcal{L} = \sum_t \left[\frac{1}{2\sigma_t^2}\,\mathcal{L}_t
+ \log \sigma_t\right] ,
$$

dove il primo termine riduce il peso dei compiti rumorosi e il secondo
impedisce la soluzione degenere $\sigma_t \to \infty$, che azzererebbe il peso
di tutti i compiti. In questo modo i pesi smettono di essere iperparametri e
diventano parametri da apprendere.

A parametri della rete fissati, il minimo rispetto a $\sigma_t$ si trova in
forma chiusa ed è $\sigma_t^2 = \mathcal{L}_t$. In quel punto il compito pesa
$1/(2\mathcal{L}_t)$, cioè in modo inversamente proporzionale alla propria loss
corrente. La loss congiunta vale allora $\tfrac12\sum_t (1 +
\log\mathcal{L}_t)$. In altri termini, il criterio equivale, a meno di
costanti, a minimizzare la somma dei logaritmi delle loss, e nessun compito può
comandare l'addestramento solo perché i suoi errori sono numeri grandi. In
pratica si apprende $s_t = \log\sigma_t^2$, che evita la divisione per zero e
non ha vincoli di segno.

Il coefficiente che moltiplica la loss cambia con il tipo di compito. In un
compito di classificazione $\sigma_t^2$ svolge un'altra funzione, quella di
temperatura di una softmax, e il peso che ne deriva è $1/\sigma_t^2$, senza
il $2$. Per una regressione e una classificazione, ad esempio, la loss
congiunta è
$\frac{1}{2\sigma_1^2}\mathcal{L}_1 + \frac{1}{\sigma_2^2}\mathcal{L}_2 +
\log\sigma_1 + \log\sigma_2$. L'ultimo passaggio della derivazione, quello che
le dà questa forma, è però un'approssimazione, esatta soltanto per
$\sigma_2 = 1$.

Sulla domanda preliminare, cioè quali compiti convenga addestrare insieme, non
esiste una teoria utilizzabile. Le misure di affinità fra compiti sono un'area
di ricerca aperta, e in pratica si procede empiricamente: si provano i compiti
a coppie e si tengono quelli che aiutano.

`````

## In pratica: il guadagno si misura, e può essere negativo

Che un compito imparentato aiuti e uno che non c'entra niente danneggi si può
verificare con un esperimento.

Costruiamo una **quantità nascosta**, cioè un numero che non si osserva
direttamente ma si ricava dall'ingresso con una regola fissa. Il compito
principale, quello che ci sta a cuore, chiede di predire quel numero, e
dispone di pochissimi esempi etichettati: quaranta. Accanto gli mettiamo un
compito **ausiliario**, cioè un compito di contorno che serve solo ad aiutare
il primo e che dispone di molti esempi: ottocento.

Proviamo due compiti ausiliari. Il primo è imparentato con il principale,
perché chiede il *quadrato* della stessa quantità nascosta; il secondo non
c'entra niente, perché il suo bersaglio è puro caso e nessuna rete lo può
imparare. A questo punto confrontiamo tre addestramenti con lo stesso identico
tronco (senza ausiliario, con quello imparentato, con quello inutile), e
ripetiamo poi due volte l'addestramento con l'ausiliario inutile, dandogli
ogni volta un peso minore.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)   # su una macchina carica i thread si ostacolano

D, H = 12, 64
N_ETICHETTATI, N_AUSILIARI, N_TEST = 40, 800, 2000   # poche etichette dove servono

def dati(seme):
    g = torch.Generator().manual_seed(seme)
    n = N_AUSILIARI + N_TEST
    X = torch.randn(n, D, generator=g)
    w = torch.randn(D, generator=g)
    nascosto = torch.tanh(X @ w)                 # la quantità che conta davvero
    return X, {
        "principale": nascosto,                  # etichettata solo su 40 esempi
        "parente":    nascosto ** 2,             # dipende dalla STESSA quantità
        # bersaglio che non dipende da X: nessuna rete può impararlo
        "rumore":     torch.randn(n, generator=g),
    }

def addestra(X, y, ausiliario, seme, passi=800, peso=1.0):
    torch.manual_seed(seme)
    tronco = nn.Sequential(nn.Linear(D, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh())
    teste = nn.ModuleDict({k: nn.Linear(H, 1) for k in y})
    ott = torch.optim.Adam(list(tronco.parameters()) + list(teste.parameters()),
                           lr=3e-3)
    for _ in range(passi):
        # il compito principale vede 40 esempi, l'ausiliario ne vede 800
        perdita = F.mse_loss(teste["principale"](tronco(X[:N_ETICHETTATI])).squeeze(-1),
                             y["principale"][:N_ETICHETTATI])
        if ausiliario:
            perdita = perdita + peso * F.mse_loss(
                teste[ausiliario](tronco(X[:N_AUSILIARI])).squeeze(-1),
                y[ausiliario][:N_AUSILIARI])
        ott.zero_grad(); perdita.backward(); ott.step()
    with torch.no_grad():
        pred = teste["principale"](tronco(X[N_AUSILIARI:])).squeeze(-1)
        return F.mse_loss(pred, y["principale"][N_AUSILIARI:]).item()

def prova(ausiliario, peso=1.0):
    """L'errore sul test di ciascuno dei cinque semi."""
    return [addestra(*dati(s)[:2], ausiliario, s, peso=peso) for s in range(5)]

base = prova(None)                       # cinque semi per configurazione
media_base = sum(base) / len(base)
print(f"ausiliario: {'nessuno':<14} errore sul test {media_base:.4f}   (  +0%)")
for ausiliario, peso in (("parente", 1.0), ("rumore", 1.0),
                         ("rumore", 0.1), ("rumore", 0.01)):
    errori = prova(ausiliario, peso)
    media = sum(errori) / len(errori)
    # lo stesso seme con e senza ausiliario: stessi dati, stessa partenza
    per_seme = [100 * (e - b) / b for e, b in zip(errori, base)]
    nome = ausiliario if peso == 1.0 else f"{ausiliario} x{peso}"
    print(f"ausiliario: {nome:<14} errore sul test {media:.4f}"
          f"   ({100 * (media - media_base) / media_base:+4.0f}%;"
          f" semi da {min(per_seme):+.0f}% a {max(per_seme):+.0f}%)")
```

```text
ausiliario: nessuno        errore sul test 0.2829   (  +0%)
ausiliario: parente        errore sul test 0.0993   ( -65%; semi da -82% a -39%)
ausiliario: rumore         errore sul test 0.3523   ( +25%; semi da +15% a +36%)
ausiliario: rumore x0.1    errore sul test 0.3038   (  +7%; semi da -2% a +17%)
ausiliario: rumore x0.01   errore sul test 0.2871   (  +1%; semi da -2% a +7%)
```

Ogni numero è la media di cinque prove che differiscono solo per il seme, cioè
per il punto da cui parte il generatore di numeri casuali: le cinque prove
hanno quindi pesi iniziali diversi e dati diversi. Si usano cinque prove perché
una prova sola misurerebbe anche la fortuna.

Presi da soli, gli errori non dicono niente, perché dipendono dalla scala delle
quantità da predire, che abbiamo scelto noi: conta il confronto fra le righe.
Fra parentesi, accanto alla variazione media, compaiono la variazione più bassa
e quella più alta fra i cinque semi; ogni seme è confrontato con lo stesso seme
senza ausiliario (stessi dati, stessa partenza).

- senza ausiliario l'errore è $0{,}2829$: quaranta esempi sono pochi, e il
  confronto con le altre righe lo mostra;
- con l'ausiliario imparentato l'errore scende a $0{,}0993$, cioè il 65% in
  meno, e su ogni seme cala fra il 39% e l’82%. Il secondo compito non
  condivide con il primo le etichette, ma la *quantità nascosta* da cui
  entrambi dipendono, e ottocento esempi su quella quantità hanno insegnato al
  tronco più di quanto potessero insegnargli quaranta;
- con l'ausiliario che non ha niente da insegnare l'errore sale a $0{,}3523$,
  cioè il 25% in più, e cresce su tutti e cinque i semi, fra il 15% e il 36%:
  avere quell'ausiliario è peggio che non averlo. La capacità che il tronco
  impiega per inseguire quel bersaglio è sottratta al compito che contava.

Il risultato dell'ausiliario inutile è il più importante dei tre, perché
mostra che [il multi-compito non è una tecnica che si aggiunge senza rischio:
nel caso peggiore fa danno]{.pt-matita}. Si noti però che il bersaglio di
quell'ausiliario è rumore puro, un caso estremo che nessuna rete può imparare.
L'esperimento misura quindi con precisione la prima delle due cause di danno,
la capacità del tronco sprecata (la seconda sono le richieste incompatibili
che due compiti fanno al tronco, i gradienti in conflitto). Un compito diverso
ma *imparabile* fa in genere molto meno danno di così.

Il $+25\%$, poi, vale soltanto per una scelta precisa dei pesi: le righe
`parente` e `rumore` sommano i due errori con lo stesso peso, cioè
$\lambda_1 = \lambda_2 = 1$ (le $\lambda$ sono i pesi con cui i due compiti
entrano nella somma). È la scelta più innocente possibile, ma anche la meno
difendibile, perché lascia che a comandare l'addestramento sia il compito con
i numeri più grandi, senza che nessuno lo abbia deciso.

Le ultime due righe dell'uscita ripetono le stesse cinque prove con
l'ausiliario pesato $\lambda = 0{,}1$ e $\lambda = 0{,}01$. Con il primo peso
il danno medio scende a $+7\%$, e su almeno un seme l'ausiliario aiuta (le
variazioni vanno da $-2\%$ a $+17\%$); con il secondo scende a $+1\%$, un
valore che sui cinque semi non si distingue da zero (da $-2\%$ a $+7\%$). Il
*trasferimento negativo*, cioè il danno che un compito fa a un altro, dipende
perciò dalla coppia di compiti e dal peso che le si dà, non dalla sola coppia.

Un'avvertenza simile vale per il $-65\%$, il risultato migliore dei tre. Il
compito «parente» è imparentato con il principale quanto è possibile esserlo:
il suo bersaglio si ricava dalla stessa quantità nascosta con un calcolo fisso
(il quadrato), e nient'altro. Non ha quindi nessuna difficoltà propria, e chi
ha imparato il compito principale ha già tutto ciò che serve per il «parente».

Vale quasi del tutto anche il contrario: chi ha imparato il «parente» ha ciò
che serve per il compito principale, tranne il segno. Un numero e il suo
opposto hanno lo stesso quadrato. Dal «parente», quindi, il tronco impara quale
combinazione degli ingressi guardare, cioè la direzione $\mathbf{w}$ della
quantità nascosta $\tanh(\mathbf{x}^\top\mathbf{w})$; il segno di quella
quantità, invece, deve impararlo dai soli quaranta esempi etichettati. Il
$-65\%$ è dunque vicino al massimo che un compito in più può dare, e non
rappresenta un caso tipico, perché due compiti davvero distinti condividono
una parte della struttura, non tutta.

Che compiti in competizione peggiorino il risultato è documentato anche su
scala ben più grande di questa {cite}`standley2020tasks`. Quanto danno
facciano dipende dalla parentela fra i compiti, e stabilire quali convenga
addestrare insieme è in larga parte un problema aperto: si procede misurando,
cioè provando i compiti a coppie, più che deducendolo.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Una rete può imparare più compiti insieme: un tronco comune elabora
  l'ingresso una volta sola per tutti, e in cima c'è una testa per ogni
  risposta da dare. È l'ufficio con l'archivio comune e gli sportelli
  specializzati.
- Il compito in più aiuta per tre motivi diversi: porta altri esempi; fa da
  freno, perché le soluzioni di comodo che bastano a un compito solo smettono
  di convenire quando la stessa rappresentazione deve servire anche a un
  altro; indica alla rete dove guardare, cioè quali dettagli conviene notare.
- Aiuta soprattutto quando il compito che ci sta a cuore ha pochi esempi; se
  ne ha tanti, il vantaggio si riduce fino a sparire.
- Il vantaggio c'è solo se i compiti sono imparentati. Se non lo sono, si
  contendono lo stesso tronco e ottengono risultati peggiori di quando erano
  separati: il latino aiuta con l'italiano, non con il nuoto. Nessuna formula
  permette di saperlo prima: lo si scopre provando.
- Un problema pratico è quanto deve pesare ciascun compito nella somma
  degli errori: se uno misura metri e l'altro una probabilità, quello con i
  numeri più grandi comanda l'addestramento senza che nessuno lo abbia deciso.
  I pesi si possono regolare a mano, oppure si può lasciare che sia la rete a
  fidarsi meno dei compiti su cui è più incerta.
- Su un caso costruito apposta, un compito ausiliario imparentato ha tolto il
  65% dell'errore, e uno fatto di numeri casuali ne ha aggiunto il 25%: la
  tecnica non è neutra. I due risultati sono però estremi, e valgono quando i
  due compiti hanno lo stesso peso nella somma: con un peso dieci volte minore
  per l'ausiliario, il danno medio scende dal 25% al 7%.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- L’apprendimento multi-compito addestra una rete su più compiti insieme,
  attraverso una rappresentazione condivisa: un tronco comune e una testa per
  compito (*condivisione dura*), oppure reti separate tenute vicine da una
  penalità (*condivisione morbida*).
- Caruana distingue più meccanismi da cui nasce il guadagno: l'amplificazione
  statistica (più segnale sulla stessa feature, soprattutto se il compito
  principale ha poche etichette), la selezione degli attributi e
  l'eavesdropping (un compito indica alla rete che cosa conviene
  rappresentare), il bias di rappresentazione (la ricerca preferisce le
  soluzioni che servono a tutti i compiti). Nella forma quantitativa di Maurer
  e colleghi il termine della rappresentazione condivisa si ripartisce su tutti
  gli $mT$ esempi, quello dei predittori specifici no.
- L'argomento di Caruana è statistico: i segnali dei compiti collegati fanno
  da bias induttivo, e cercare un'ipotesi che spieghi tutti i compiti
  restringe lo spazio delle soluzioni. È una forma di regolarizzazione, e per
  questo rende di più dove la varianza è alta, cioè con pochi dati.
- Il rovescio del guadagno è il trasferimento negativo: compiti non
  imparentati si contendono la rappresentazione e peggiorano il risultato. La
  diagnosi meccanica è data dai gradienti in conflitto; proiettarli (PCGrad) è
  il rimedio più noto, ma la sua utilità effettiva è contestata dai confronti su
  larga scala.
- Le loss dei compiti non sono commensurabili fra loro, e per questo i pesi
  $\lambda_t$ non si fissano a occhio. Invece di cercarli a mano, li si può
  apprendere trattandoli come incertezza di ciascun compito
  ($\mathcal{L} = \sum_t [\mathcal{L}_t/(2\sigma_t^2) + \log\sigma_t]$ per una
  regressione, con $1/\sigma_t^2$ al posto di $1/(2\sigma_t^2)$ per una
  classificazione). All'ottimo ogni compito pesa in proporzione inversa alla
  propria loss, e il criterio diventa la somma dei logaritmi delle loss.
- Su un caso costruito, un ausiliario imparentato toglie il 65% dell'errore e
  un ausiliario fatto di puro rumore ne aggiunge il 25%: la tecnica non è
  neutra. Entrambi i numeri sono estremi (il «parente» è una funzione
  deterministica del bersaglio principale) e valgono per $\lambda_t$ uguali:
  con l'ausiliario pesato $0{,}1$ il danno medio scende al 7%, con $0{,}01$
  all’1%, che sui cinque semi non si distingue da zero.
```
`````

Il tronco condiviso può servire più compiti perché la profondità costruisce
una scala di descrizioni, dal bordo alla forma, che non è legata al compito
per cui è nata. Da qui parte il {doc}`meta-apprendimento <meta-apprendimento>`,
con una domanda: se quella scala non è legata ai compiti che l'hanno
costruita, quanti esempi bastano per farla servire a un compito nuovo, che
non esisteva ancora quando è nata?

---
titolo_ricerca: "Flusso di lavoro in PyTorch: dal problema al modello"
descrizione: "Come si affronta un problema di deep learning con PyTorch: sei
  stazioni dal dato al modello, scelta di loss, miglioramento e predizione su
  dati nuovi."
---
# Il flusso di lavoro: dal problema al modello

Se si chiede a chi lavora con le reti neurali quale sia la parte difficile del
mestiere, quasi nessuno risponde "scrivere il modello". Il modello, infatti,
occupa venti righe, e abbiamo già visto tutto ciò che contiene: i tensori,
`nn.Module`, il training loop con i suoi cinque passi. La parte difficile è
l'ordine delle operazioni: sapere che cosa guardare per primo, che cosa
cambiare quando il risultato non migliora e quando fermarsi.

L'ordine, però, è sempre lo stesso: lo si impara una volta e lo si ripete su
qualunque problema. Che si tratti di prevedere il valore di una casa o di
riconoscere un tumore in una radiografia, le stazioni da attraversare non
cambiano.

## Sei stazioni, sempre le stesse

La {numref}`fig-flusso-pytorch` le dispone in sequenza, e fa da mappa di tutto
il lavoro che serve per addestrare un modello.

```{figure} ../figures/flusso-di-lavoro-pytorch.svg
:name: fig-flusso-pytorch
:alt: Sei riquadri numerati collegati in sequenza (il problema, i dati, il modello, l'addestramento, la valutazione, salvare e usare) e una freccia tratteggiata che dalla quinta stazione torna alla terza, etichettata «non va? si cambia una cosa sola e si riprova».
:width: 90%

Il flusso di lavoro di un progetto PyTorch. Il percorso si attraversa una
volta in linea retta e poi decine di volte in circolo tra le stazioni 3 e 5:
è lì, non nella scrittura del modello, che si consuma il tempo.
```

Le sei stazioni si chiamano **problema**, **dati**, **modello**,
**addestramento**, **valutazione** e **uso**.

Le prime due non riguardano PyTorch, eppure sono quelle che decidono l'esito:
in esse si stabilisce che cosa si vuole predire, e a partire da quali dati. Le
tre stazioni centrali (scegliere il modello, addestrarlo, misurarlo) formano il
ciclo di lavoro vero e proprio, che si percorre decine di volte.

L'ultima stazione consiste nel mettere il modello al lavoro per qualcuno che
non sia chi l'ha costruito, ed è quella che quasi sempre ci si dimentica di
pianificare. La riprende per esteso il [capitolo
sull'MLOps](../MLOps/overview.md), che si occupa appunto di mantenere in
funzione i modelli mentre qualcuno li usa.

`````{tab} Elementare
Qualunque ricetta, anche nuova, si prepara con gli stessi passaggi e nello
stesso ordine. Prima decidi quale piatto vuoi ottenere (la stazione 1), poi
controlli che cosa hai in dispensa (2). Solo allora scegli il procedimento (3).
Insieme al procedimento decidi due cose che si dimenticano sempre: che cosa
vorrà dire che il piatto è «venuto bene» (salato al punto giusto? cotto al
punto giusto?) e di quanto correggerai a ogni aggiustamento, se di un pizzico o
di mezza manciata.

A quel punto cucini (4) e assaggi (5). L'assaggio è il passaggio che distingue
chi cucina bene, e va fatto su una porzione che non hai ancora toccato, non sul
cucchiaio che hai già leccato. Assaggiando quello, ti convinceresti che il
piatto è buono soltanto perché lo hai preparato tu. Se manca il sale torni
indietro e cambi *una sola variabile*; altrimenti, al secondo assaggio, non
sapresti se il merito è del sale o del tempo di cottura.

In questo andirivieni si nasconde una trappola, nota a chiunque abbia cucinato
a lungo lo stesso piatto: a forza di assaggiare e correggere, il palato si
abitua, e dopo il quinto cucchiaio non senti più il sale che c'è. Gli assaggi,
cioè, si consumano: più ne usi per decidere, meno ti puoi fidare di quelli che
seguono.

Per questo conta il momento in cui il piatto va in tavola (6). [Chi lo mangia
non ha cucinato, quindi il suo giudizio è l'unico rimasto intatto]{.pt-matita},
e puoi averlo una volta sola: se lo chiami in cucina a metà cottura e correggi
il piatto secondo il suo parere, hai consumato anche il suo giudizio.
`````

`````{tab} Superiore
Formalmente, si fissano uno spazio di ipotesi $\mathcal{H} = \{f_\theta\}$
(l'architettura), una loss $\ell$ definita sul singolo esempio e un algoritmo di
ottimizzazione; i parametri $\theta$ si stimano minimizzando il rischio
empirico sugli $m$ esempi di addestramento,

$$
\hat{\theta} = \arg\min_{\theta} \frac{1}{m} \sum_{i=1}^{m}
\ell\big(f_\theta(\mathbf{x}_i), y_i\big);
$$

poi si misura il rischio su un campione indipendente. Questa misura stima senza
distorsione l'errore di generalizzazione di $f_{\hat{\theta}}$, ma soltanto
finché il campione non viene usato per scegliere.

Le stazioni 3–5 formano un ciclo di ricerca sugli iperparametri e
sull'architettura, guidato dalla metrica di validazione. Ogni decisione presa
guardando quella metrica la rende un po’ meno attendibile, perché il set di
validazione diventa a poco a poco parte dell'addestramento. [Per questo il test
set si usa una volta sola, alla fine: è l'unica stima onesta che
rimane]{.pt-matita}. Il {doc}`capitolo sul machine learning
</MachineLearning/overview>` approfondisce l'argomento nella sezione su
[overfitting e validazione](../MachineLearning/overfitting-validazione.md).
`````

## Un problema di cui conosciamo già la risposta

Il modo migliore per imparare un flusso di lavoro è percorrerlo su un problema
*truccato*, cioè su un problema di cui conosciamo in anticipo la soluzione,
perché così si può verificare a colpo d'occhio se il modello l'ha trovata.
Costruiamo quindi dei dati con una formula nota (una retta di pendenza $0{,}7$
e intercetta $0{,}3$), poi dimentichiamo la formula e consegniamo al modello
soltanto i punti.

La retta basta anche a capire che cosa sia un peso. La pendenza di una retta
indica di quanto la retta sale ogni volta che ci si sposta di uno verso destra;
l’intercetta è l'altezza alla quale la retta taglia l'asse verticale, il punto
da cui parte. Nel vocabolario delle reti neurali questi due numeri si chiamano
peso $w$ e bias $b$, e il modello di questo problema si scrive
$\hat{y} = wx + b$. Un `nn.Linear(1, 1)` ha questi due parametri.

In altri termini, il peso dice quanto conta l'ingresso, e il bias da quale
valore si parte. Una rete reale ha milioni di parametri invece di due, ma il
compito di ciascuno resta lo stesso.

```python
import torch
from torch import nn

torch.manual_seed(42)          # stessi numeri casuali a ogni esecuzione

# I parametri "veri": il modello dovrà ritrovarli da solo, senza mai vederli.
peso_vero, bias_vero = 0.7, 0.3

X = torch.arange(0, 1, 0.02).unsqueeze(dim=1)   # 50 punti, shape (50, 1)
y = peso_vero * X + bias_vero                   # shape (50, 1)

taglio = int(0.8 * len(X))                      # 80% per addestrare, 20% per il test
X_train, y_train = X[:taglio], y[:taglio]       # (40, 1)
X_test,  y_test  = X[taglio:], y[taglio:]       # (10, 1)
```

Due dettagli del codice si ritrovano in ogni progetto. Il primo è
`unsqueeze(dim=1)`, che trasforma la fila di cinquanta numeri in una tabella di
cinquanta righe e una colonna. Gli strati di PyTorch, infatti, si aspettano una
riga per ogni esempio e, su ogni riga, le caratteristiche di quell'esempio (in
inglese *feature*, la parola che si troverà nel codice: `in_features`,
`out_features`). Qui la caratteristica è una sola, ma la colonna serve lo
stesso, ed è facile dimenticarla: per questo la forma sbagliata dei tensori è
il primo dei [tre errori più comuni](errori-comuni.md).

Il secondo è `manual_seed`, che fissa il seme del generatore di numeri casuali.
Senza questa riga due esecuzioni dello stesso codice danno risultati diversi, e
non si può nemmeno ripetere un esperimento. Fissare il seme, però, non basta
per dire che un miglioramento sia reale: per stabilirlo si ripete
l'esperimento con più semi, come spiega la sezione {doc}`dal notebook agli
script <dal-notebook-agli-script>`.

Il modello è il più semplice che si possa scrivere: un `nn.Linear` con un
ingresso e un'uscita, cioè una retta con due soli numeri da imparare.

```python
class RegressioneLineare(nn.Module):
    def __init__(self):
        super().__init__()
        self.strato = nn.Linear(in_features=1, out_features=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.strato(x)

modello = RegressioneLineare()
print(modello.state_dict())   # peso e bias, per ora casuali
# OrderedDict({'strato.weight': tensor([[0.7645]]), 'strato.bias': tensor([0.8300])})
```

Lo `state_dict`, che già conosciamo, qui contiene soltanto due numeri, che
hanno già un valore anche se nessuno ha ancora addestrato il modello: un
modello nasce sempre con dei valori casuali, che PyTorch estrae nel momento in
cui lo si costruisce. L'addestramento parte da quei valori, e anche per questo
conta `manual_seed`, che fissa pure quell'estrazione. Il peso iniziale,
$0{,}7645$, somiglia al valore vero $0{,}7$ per pura coincidenza; il bias
iniziale, $0{,}83$ contro $0{,}3$, è invece molto distante.

Passiamo al ciclo di addestramento, che differisce in tre punti da quello della
sezione sul [training loop](addestramento.md). Anzitutto qui i quaranta punti
entrano tutti insieme a ogni iterazione, e non divisi in mini-batch, perché
quaranta punti starebbero comunque in un mini-batch solo. Di conseguenza
un'epoca e un'iterazione (una singola correzione dei pesi) coincidono, mentre
su MNIST un'epoca comprendeva quasi mille iterazioni. In secondo luogo
l'ottimizzatore è SGD e non Adam: con due soli parametri il vantaggio di Adam
(un passo diverso per ciascuno) non si vede, e SGD permette di seguire meglio
che cosa succede. Infine, ogni tanto ci si ferma a misurare l'errore anche sui
dati messi da parte.

```python
criterio = nn.L1Loss()                                     # errore assoluto medio
# lr è il learning rate, il "passo" del training loop
ottimizzatore = torch.optim.SGD(modello.parameters(), lr=0.01)

for epoca in range(1000):
    modello.train()
    y_pred = modello(X_train)
    perdita = criterio(y_pred, y_train)
    ottimizzatore.zero_grad()
    perdita.backward()
    ottimizzatore.step()

    if epoca % 199 == 0:                                   # il "termometro"
        modello.eval()
        with torch.no_grad():
            perdita_test = criterio(modello(X_test), y_test)
        print(f"epoca {epoca:>4} | train {perdita.item():.4f} "
              f"| test {perdita_test.item():.4f}")

print(modello.state_dict())
```

```text
epoca    0 | train 0.5552 | test 0.5740
epoca  199 | train 0.0103 | test 0.0003
epoca  398 | train 0.0013 | test 0.0138
epoca  597 | train 0.0103 | test 0.0003
epoca  796 | train 0.0013 | test 0.0138
epoca  995 | train 0.0103 | test 0.0003
OrderedDict({'strato.weight': tensor([[0.6968]]), 'strato.bias': tensor([0.3025])})
```

Alla fine dell'addestramento `state_dict()` stampa due numeri molto vicini a
$0{,}7$ e $0{,}3$: sono $0{,}6968$ e $0{,}3025$, che arrotondati al centesimo
danno $0{,}70$ e $0{,}30$. Non coincidono con i valori veri perché la discesa
del gradiente non raggiunge il valore esatto: ci arriva soltanto *abbastanza*
vicino. [È una verifica che nella maggior parte dei problemi veri non potremo
mai fare, e per questo conviene farla almeno una volta]{.pt-matita}: qui
sappiamo con certezza che l'intero procedimento funziona.

Si noti che nelle ultime epoche i valori si ripetono: $0{,}0103$ e $0{,}0013$
ricompaiono a turno. Verso la fine la perdita non si stabilizza su un valore,
ma a ogni iterazione passa dall'uno all'altro dei due. Lo stesso accade alla
colonna del test, ma sulla stessa riga le due colonne non guardano gli stessi
pesi: la perdita di addestramento si misura prima della correzione dei pesi,
quella di test dopo. Ne segue che, quando una colonna mostra il suo valore
alto, l'altra mostra quello basso.

La causa di questa alternanza sta nella funzione di perdita scelta nel codice.
La `nn.L1Loss`, cioè l'errore assoluto medio, corregge sempre della stessa
quantità, sia quando il modello è lontanissimo dal bersaglio sia quando ne
dista un capello: sbagliare di $10$ o sbagliare di $0{,}001$ produce la stessa
spinta, quindi avvicinandosi al bersaglio la correzione non «frena». Verso la
fine, inoltre, i residui (le differenze fra la stima del modello e il valore
vero) hanno tutti lo stesso segno. In questa situazione il bias si sposta ogni
volta di $0{,}01$, il learning rate scritto nel codice, e anche il peso si
sposta ogni volta di una quantità fissa.

Per questo, quando il modello arriva a un capello dal valore giusto, la
correzione successiva lo scavalca, e quella dopo lo scavalca all'indietro. Da
quel momento il modello oscilla per sempre attorno al valore giusto, e i
parametri si alternano fra due soli valori (un ciclo di periodo 2), con
un'ampiezza più o meno pari al passo.

Questo spiega anche perché la riga che misura sui dati messi da parte (il
"termometro" del codice) stampa ogni $199$ epoche e non ogni $200$. Stampando
ogni $200$ epoche, cioè a intervalli pari, si guarderebbe sempre la stessa fase
del ciclo: dopo la prima riga se ne vedrebbero quattro con lo stesso identico
numero, e il modello sembrerebbe fermo sull'ottimo mentre gli sta oscillando
attorno. Con $199$, che è dispari, si vedono tutte e due le fasi.

`````{tab} Elementare
La `L1Loss` conta gli sbagli così come sono: misura la distanza media fra la
risposta del modello e quella che dovrebbe dare. Se stampa $0{,}05$ e il
modello sta predicendo dei prezzi in euro, vuol dire che sbaglia in media di
cinque centesimi, un numero che si può spiegare a chiunque.

C'è anche un secondo modo di contare gli sbagli, e scegliere l'uno o l'altro
cambia ciò che il modello impara. Il secondo modo moltiplica ogni sbaglio per
sé stesso, quindi uno sbaglio doppio pesa quattro volte tanto, e uno sbaglio
dieci volte più grande pesa cento volte tanto: è l'errore al quadrato, quello
di `nn.MSELoss`.

Prendiamo dieci case di cui il modello stima il prezzo: nove stime sono
sbagliate di mille euro, una di diecimila. Sommando gli euro, la casa con
l'errore grande pesa diecimila contro novemila, poco più di tutte le altre
insieme. Sommando i quadrati, pesa undici volte tutte le altre insieme: cento
milioni contro nove milioni.

Con i quadrati comanda l'errore che grida più forte: il modello passa la
giornata a inseguire quell'unica casa, che magari è soltanto una cifra battuta
male nel listino, e intanto peggiora sulle altre nove. Sommando gli euro,
invece, quasi la ignora, ed è un vantaggio finché la cifra è sbagliata. Il
rovescio però è serio: se quella casa è vera (una villa in mezzo ai
monolocali), la misura che la ignora ti lascia un modello che sulle ville
sbaglierà sempre.

La misura al quadrato, in compenso, frena: man mano che ci si avvicina al
valore giusto la spinta a correggere diminuisce, e con questa misura
l'oscillazione fra i due valori non ci sarebbe. La via di mezzo è la
`nn.SmoothL1Loss`, che usa i quadrati per gli sbagli piccoli e conta gli euro
così come sono per quelli grandi: in questo modo frena vicino al bersaglio
senza farsi trascinare dalla villa.

Nel nostro problema truccato la scelta cambia pochissimo, perché i punti stanno
esattamente sulla retta e non c'è nessuna villa: quella piccola oscillazione è
tutto l'errore che rimane.

Dei due numeri stampati su ogni riga, quello da guardare è il secondo, perché è
l'unico calcolato su domande mai viste: lo si misura sui dieci punti messi da
parte, che stanno tutti in fondo alla retta, oltre quelli usati per imparare.

Guardando quel numero sei volte durante l'addestramento, però, prendiamo la
stessa scorciatoia del programma su MNIST. Su un problema truccato come questo
la scorciatoia è innocua, perché non decidiamo niente in base a quel numero: ci
limitiamo a guardarlo scendere. In un progetto vero quel ruolo spetterebbe a
una terza porzione dei dati, la validazione, e il test resterebbe chiuso fino
alla fine.
`````

`````{tab} Superiore
`nn.L1Loss` calcola l'errore assoluto medio $\mathcal{L} =
\frac{1}{B}\sum_{i=1}^{B} |\hat{y}_i - y_i|$ sui $B$ esempi del batch (qui
tutti e quaranta), mentre `nn.MSELoss` calcola la media dei quadrati. In
pratica le due funzioni differiscono nei gradienti e nel trattamento degli
*outlier*. Il gradiente della L1 rispetto al residuo è $\pm 1$, costante,
quindi un punto molto lontano non domina l'aggiornamento: in altri termini, la
L1 è robusta. Con il learning rate fissato, però, i parametri non convergono,
ma oscillano in un intorno dell'ottimo di ampiezza $\sim \eta$.

Nel nostro caso l'oscillazione è un ciclo limite di periodo 2, e la sua
ampiezza si può calcolare. Poiché i residui cambiano segno tutti insieme, il
gradiente rispetto al bias vale $\pm 1$ e il passo è $\pm \eta$; rispetto al
peso il gradiente è $\pm \overline{|x_i|} = \pm 0{,}39$, e l'ampiezza
dell'oscillazione del peso scala nella stessa proporzione. Il ciclo è la
ragione per cui il "termometro" stampa a intervalli dispari: a intervalli pari
si campionerebbe sempre la stessa fase.

La MSE, il cui gradiente è proporzionale al residuo, converge in modo più
regolare, ma risente molto degli outlier. La `nn.SmoothL1Loss` (o *Huber*) è un
compromesso fra le due: quadratica vicino allo zero e lineare lontano da esso.
In questo problema, comunque, la scelta è quasi indifferente, perché i dati
giacciono esattamente su una retta e la loss finale è limitata soltanto dalla
granularità dei passi.

Osserviamo che nella stampa la perdita di addestramento è calcolata prima dello
`step()` e quella di test dopo, per cui i due valori di una stessa riga
appartengono a fasi opposte del ciclo. Le due perdite calcolate con gli stessi
pesi stanno invece su due righe consecutive: valgono $0{,}0103$ e $0{,}0138$
in una fase, $0{,}0013$ e $0{,}0003$ nell'altra.

I dati, inoltre, sono divisi per posizione: il test ($x \in [0{,}80;\,
0{,}98]$) sta oltre l'intervallo di addestramento ($[0;\, 0{,}78]$), quindi
misura anche un'estrapolazione, nella quale l'errore sul peso conta di più
perché viene moltiplicato per $x$. Per una retta questa divisione è innocua; in
un progetto vero il campione di test si estrae a caso, oppure per gruppo e per
data, come spiega la sezione sui {doc}`dati su misura <dati-su-misura>`.
`````

## Loss e ultimo strato: una scelta che dipende dal problema

Alla domanda "quale loss uso?" si risponde in modo quasi meccanico: la loss
dipende dal tipo di problema, e dal tipo di problema dipende anche la forma
dell'ultimo strato. Le configurazioni di base sono quattro, e corrispondono a
quattro domande che si possono porre a un modello: *quanto?*, *sì o no?*,
*quale fra tanti?*, *quali fra tanti?*

A ogni domanda corrisponde una riga della tabella, nella quale $d$ indica
quanti numeri entrano nell'ultimo strato e $K$ quante sono le categorie. Molti
errori dei principianti nascono dalla scelta della riga sbagliata.

| Tipo di problema | Ultimo strato | Funzione di perdita | Per leggere l'output |
|---|---|---|---|
| Regressione (un numero) | `nn.Linear(d, 1)` | `nn.MSELoss` o `nn.L1Loss` | niente, è già il numero |
| Classificazione binaria | `nn.Linear(d, 1)` | `nn.BCEWithLogitsLoss` | `torch.sigmoid` |
| Classificazione a $K$ classi | `nn.Linear(d, K)` | `nn.CrossEntropyLoss` | `torch.softmax(dim=1)` |
| Multi-etichetta ($K$ sì/no) | `nn.Linear(d, K)` | `nn.BCEWithLogitsLoss` | `torch.sigmoid` |

`````{tab} Elementare
Al banco di smistamento di un ufficio postale, di una stessa busta si possono
chiedere quattro cose diverse. La prima è quanto pesa: la risposta è un numero
solo, letto così com'è, ed è il caso della regressione, lo stesso dell'esempio
con la retta. La seconda è se la busta è pubblicità, sì o no: la risposta è
ancora un numero solo, che la `sigmoid` schiaccia fra zero e uno perché lo si
possa leggere come una probabilità.

La terza è a quale dei dieci reparti va mandata: il modello dà un numero per
reparto, e vince il più alto. La quarta è quali bollini vanno applicati, fra i
dieci possibili (fragile, urgente, da firmare): anche qui c'è un numero per
bollino, ma questa volta ciascuno è un sì o un no indipendente dagli altri. Fra
i reparti se ne sceglie uno solo, mentre di bollini se ne possono applicare
quanti se ne vuole: è il caso **multi-etichetta**.

Il punteggio che lo smistatore scrive sulla busta può valere meno tre come più
quaranta, perché nessuno gli ha chiesto una percentuale. Questi punteggi grezzi
sono i logit della {doc}`sezione sui moduli <moduli>`, la parola che si ritrova
nei nomi delle funzioni. Ad esempio `BCEWithLogitsLoss`, la perdita del sì o
no, vuol dire «con i logit», e li vuole grezzi perché è lei a convertirli in
probabilità, al suo interno.

Tenere i punteggi grezzi serve anche a non perdere gli sbagli grandi. Un meno
ottocento, trasformato in percentuale, diventa un numero così piccolo che il
computer esaurisce le cifre e scrive zero tondo; e da uno zero non si capisce
più né di quanto lo smistatore abbia sbagliato né in quale direzione
correggerlo.

La probabilità serve eccome, ma dopo: [`sigmoid` e `softmax` si applicano sul
risultato, quando il numero lo deve leggere una persona]{.pt-matita}. Se le
mettessi dentro il modello, come ultimo strato, la funzione di perdita
riceverebbe punteggi già convertiti e li convertirebbe una seconda volta,
schiacciandoli verso il mezzo. Con la sigmoide applicata due volte, ad esempio,
ogni risposta cade fra la metà e poco meno di tre quarti, e il modello non può
più esprimere un no deciso. È lo stesso errore già incontrato con la
cross-entropy, e anche qui il modello impara male senza nessun messaggio
d'errore: si vede soltanto che i numeri non migliorano.

Resta un'ultima regolazione, che serve appena si passa dagli esempi ai dati
reali, dove le due risposte quasi mai compaiono con la stessa frequenza. Su
mille buste, poniamo, novecentonovanta sono lettere vere e dieci pubblicità. Lo
smistatore trova subito una furbizia: rispondere sempre «lettera vera»,
sbagliare dieci volte su mille e ottenere un risultato che sulla carta sembra
ottimo, mentre tutta la pubblicità passa.

Alla funzione di perdita, però, si può dire quanto pesa ciascuna risposta. Se
una pubblicità lasciata passare conta quanto novantanove lettere vere scartate
per errore (novecentonovanta diviso dieci, il rapporto fra le due pile), le due
risposte tornano in pari, e la furbizia non conviene più.
`````

`````{tab} Superiore
[`BCEWithLogitsLoss` e `CrossEntropyLoss` incorporano rispettivamente la
sigmoide e la log-softmax, e vanno applicate direttamente ai
logit]{.pt-matita}. La ragione è numerica: il calcolo congiunto sfrutta il
*log-sum-exp trick*, che evita l'underflow di $\log(\hat{y})$ quando
$\hat{y} \to 0$. In particolare,
per un logit $z$ e un'etichetta $y \in \{0, 1\}$ la perdita calcolata da
`BCEWithLogitsLoss` si scrive

$$
\ell(z, y) = \max(z, 0) - z\,y + \log\big(1 + e^{-|z|}\big),
$$

che non produce overflow per nessun valore di $z$: si tratta dello stesso
trucco, applicato a due termini. Ad esempio, con $z = -800$ e $y = 1$ la
sigmoide vale zero in virgola mobile e $\log \sigma(z)$ vale $-\infty$, mentre
la forma stabile dà $0 + 800 + \log(1 +
e^{-800}) \approx 800$, la perdita corretta. Le versioni prive della
normalizzazione interna (`nn.BCELoss`, `nn.NLLLoss`) esistono per i casi in cui
la normalizzazione è già avvenuta, ma nel dubbio si usa sempre la variante con
i logit.

**Forma dei tensori.** `BCEWithLogitsLoss` richiede target `float32` con la
stessa shape dei logit, e di solito all'uscita si applica `squeeze(1)`,
$(B,1) \to
(B,)$; con `squeeze()` senza argomento, un batch formato da un solo esempio
perderebbe anche il suo asse. `CrossEntropyLoss` richiede logit $(B,K)$ e
target $(B,)$ di dtype `int64`, cioè gli indici di classe. Un one-hot di
interi solleva un errore: la forma $(B,K)$ passa soltanto in `float`, dove
viene letta come una distribuzione di probabilità sulle classi.

Quando le classi sono molto sbilanciate, entrambe le funzioni accettano un peso
per classe (`weight`, oppure `pos_weight` per il caso binario), che aumenta il
contributo della classe rara.
`````

## Il ciclo di miglioramento: una leva alla volta

Supponiamo che il modello giri senza errori, ma che il numero che conta (quello
sui dati messi da parte, non quello sui dati su cui ha studiato) non sia
abbastanza buono. È la fase che occupa la maggior parte del tempo di un
progetto, e anche quella in cui si prendono le decisioni peggiori: si cambiano
cinque cose insieme, il risultato migliora, ma non si sa quale delle cinque
abbia funzionato, e quindi nemmeno su quale insistere.

`````{tab} Elementare
[Un rubinetto che gocciola non si ripara smontando tutto il bagno]{.pt-matita}:
l'idraulico chiude l'acqua, cambia una guarnizione, riapre e controlla.
Interviene su una cosa alla volta, e comincia dal pezzo che si rompe più
spesso. Per un modello le manopole da girare sono sei.

1. Più dati, o dati migliori: è la manopola più efficace, e la più noiosa da
   usare. Di solito mille esempi in più valgono più di qualunque astuzia
   nell'architettura.
2. Addestrare più a lungo, tenendo d'occhio l'errore sulla validazione, che fa
   da simulazione d'esame: se quell'errore ricomincia a salire, il momento di
   fermarsi è già passato.
3. Un modello più capiente, con più strati e più unità, ma solo dopo aver
   verificato che quello piccolo non basta: su dati sbagliati, un modello
   grande impara a memoria le cose sbagliate.
4. Il passo, cioè il learning rate, è la manopola più delicata delle sei, e la
   prima da controllare se l'addestramento è instabile o se l'errore non
   scende. Funziona come quella della temperatura di una doccia: la posizione
   giusta è una sola e cade in un margine stretto, e spostare il passo di un
   fattore dieci, in su o in giù, separa un modello che impara da uno che non
   parte. Il valore giusto si trova con un breve addestramento di prova, in cui
   il passo cresce a ogni iterazione, come quando si gira piano la manopola
   verso il caldo. Non è il valore in cui l'acqua comincia a scottare, cioè
   quello in cui l'errore si impenna, ma uno nettamente più basso, dove
   l'errore scendeva più in fretta.
5. I freni, che rendono di proposito più difficile lo studio del modello,
   perché non si limiti a memorizzare (sono il *dropout* e il *weight decay*,
   spiegati nel {doc}`capitolo sul deep learning </DeepLearning/overview>`).
   Si aggiungono solo se la distanza fra l'errore in addestramento e quello in
   validazione si allarga.
6. Cambiare strada: passare a un'altra architettura, oppure partire da un
   modello già addestrato da altri, il *transfer learning* del [capitolo sulla
   visione](../VisioneArtificiale/classificazione-transfer.md).

L'idraulico scrive sul foglio dell'intervento che cosa ha toccato, e lo stesso
vale per te: prima di ogni prova fissa il seme casuale, poi annota in un
quaderno di laboratorio che cosa hai cambiato e quale risultato hai ottenuto.

La regola di una manopola alla volta vale finché sei tu a girarle. Se invece
lanci le prove in blocco e vai a dormire, conviene estrarre i valori a caso
anziché disporli in una griglia ordinata. Con due manopole e nove prove, ad
esempio, la griglia prova tre valori per manopola in tutte le combinazioni,
quindi della temperatura avrai visto soltanto tre valori; nove estrazioni a
caso te ne fanno vedere nove. E poiché spesso una delle due manopole conta
molto più dell'altra, vedere più valori di quella è ciò che fa la
differenza.

Prima di girare una qualunque delle sei manopole, però, viene un controllo che
richiede cinque minuti: l'idraulico apre il rubinetto e guarda se l'acqua
arriva, perché se non arriva la guarnizione non c'entra. Per un modello, aprire
il rubinetto vuol dire addestrarlo su un solo gruppo di esempi, una decina, con
un passo normale e senza freni, finché l'errore non è quasi zero.

Una rete con molti più pesi che esempi, infatti, ha di norma abbastanza numeri
da regolare per imparare a memoria dieci esempi, uno per uno. Se la tua non ci
riesce, quasi sempre c'è un errore nel codice, e allora stai girando le
manopole sbagliate.
`````

`````{tab} Superiore
In termini formali, si esplora lo spazio degli iperparametri con un budget
limitato di prove, e la sensibilità del risultato non è uniforme: il learning
rate è di solito l'iperparametro che conta di più {cite}`goodfellow2016deep`, e
in ogni problema contano pochi iperparametri, diversi da un problema all'altro
{cite}`bergstra2012random`. Ne seguono due pratiche standard.

La prima è la ricerca casuale al posto della ricerca a griglia
{cite}`bergstra2012random`. Con $n$ prove su $h$ iperparametri la griglia prova
$n^{1/h}$ valori per asse (ad esempio, nove prove su due assi danno tre valori
per asse), mentre la ricerca casuale prova $n$ valori distinti *per ogni* asse.
Di conseguenza, quando la loss dipende da pochi assi, come accade di regola, la
ricerca casuale esplora quegli assi con una densità $n^{1-1/h}$ volte
maggiore.

La seconda è il **learning rate range test** {cite}`smith2017cyclical`: in un
breve addestramento di prova si fa crescere $\eta$ da un valore piccolo a uno
grande e si osserva come risponde l'addestramento. La crescita è lineare
nell'articolo originale ed esponenziale nelle implementazioni più diffuse, come
`lr_find` di fastai, che va da $10^{-7}$ a $10$ in cento iterazioni. Smith
annota il valore in cui l'accuratezza comincia a salire e quello in cui la
salita rallenta, diventa irregolare o si inverte, e li usa come estremi di un
intervallo. Le implementazioni, invece, suggeriscono il punto in cui la loss
scende più ripidamente, oppure un decimo del valore in cui la loss tocca il
minimo. In ogni caso il valore in cui la loss esplode non si usa mai, perché è
già fuori dall'intervallo utile.

C'è poi una diagnosi che precede tutto il resto: sovradattare di proposito un
solo batch di una decina di esempi. Se il modello non ci riesce con un learning
rate ordinario e senza regolarizzazione, il problema è quasi sempre un bug e
non una questione di iperparametri. Il protocollo e le cause più probabili
sono nella {doc}`sezione sui tre errori più comuni <errori-comuni>`.

Il repertorio completo delle tecniche (regolarizzazione, scheduler,
normalizzazione) si trova nel capitolo sul [deep
learning](../DeepLearning/ottimizzazione-regolarizzazione.md), mentre la
sezione [dal notebook alla produzione](../MLOps/dal-notebook-alla-produzione.md)
descrive l'infrastruttura per tenere traccia degli esperimenti.
`````

## Predire su dati nuovi: tre condizioni e due interruttori

Una volta addestrato il modello, gli si passa un dato che non ha mai visto.
L'operazione è semplice, ma fallisce spesso, perché il dato nuovo deve
soddisfare tre condizioni: trovarsi sullo stesso dispositivo del modello, e
avere lo stesso tipo e la stessa forma dei dati di addestramento (a parte la
dimensione del batch). Inoltre vanno azionati due interruttori: uno mette il
modello in modalità esame, l'altro spegne il calcolo dei gradienti.

```python
modello.eval()                                  # interruttore 1: modalità esame
with torch.no_grad():                           # interruttore 2: niente gradienti
    x_nuovo = torch.tensor([[0.95]],            # forma: (1, 1), non (1,)
                           dtype=torch.float32) # tipo: come in addestramento
    x_nuovo = x_nuovo.to(next(modello.parameters()).device)  # stesso dispositivo
    stima = modello(x_nuovo)
print(stima.item())        # ~ 0.7 * 0.95 + 0.3 = 0.965
```

La riga con `next(modello.parameters()).device` sembra più complicata di quanto
sia. Un modello, come i suoi dati, si trova fisicamente in una memoria precisa:
quella del processore o quella della scheda grafica. Modello e dati possono
lavorare insieme solo se stanno tutti e due nello stesso posto, e quella riga
legge il dispositivo su cui si trova il primo parametro del modello per
trasferirvi il dato nuovo.

Il vantaggio è che l'informazione sul dispositivo viene dal modello stesso, e
non da una variabile scritta altrove nel programma: se qualcuno sposta il
modello e dimentica di aggiornare quella variabile, il dato nuovo finisce su
un dispositivo diverso da quello del modello.

La sezione [sui tre errori più comuni](errori-comuni.md) spiega che cosa
succede quando manca una delle tre condizioni, e come si legge il messaggio
d'errore che ne risulta.

In definitiva, il flusso di lavoro consiste in queste sei stazioni e nel ciclo
che le lega. Il primo tema da esaminare nel dettaglio sono i dati, che nella
pratica richiedono più lavoro di tutto il resto.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il flusso di lavoro ha sei stazioni: decidere che cosa predire e con quali
  dati, scegliere il modello, addestrarlo, assaggiarlo, usarlo. Le tre centrali
  si ripetono in circolo, ed è lì che va tutto il tempo.
- Costruire un problema di cui si conosce la risposta (punti generati da una
  retta nota) è il modo più rapido per verificare che l'intero procedimento
  funzioni: alla fine il modello deve ritrovare i due numeri della retta.
- La domanda che si pone al modello decide l'ultimo strato e la misura
  dell'errore: quanto? sì o no? quale fra tanti? quali fra tanti? Scegliere la
  combinazione sbagliata è uno degli errori più frequenti di chi comincia.
- Per migliorare un modello si cambia un fattore alla volta: più dati, più
  tempo, un modello più grande, la manopola del passo, i freni e, infine,
  un'altra strada. Il passo è la manopola più delicata: lo si cerca con un
  breve addestramento di prova, tenendosi ben sotto il valore in cui l'errore
  si impenna.
- Prima di girare qualunque manopola si fa un controllo di cinque minuti: il
  modello deve riuscire a imparare a memoria dieci esempi. Se non ci riesce,
  con un passo normale e senza freni, l'errore è quasi sempre nel codice e non
  in una manopola.
- Per dare al modello un dato nuovo servono tre condizioni (stesso posto,
  stesso tipo di numeri, stessa forma) e due interruttori (modalità esame,
  niente appunti).
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il flusso di lavoro ha sei stazioni: problema, dati, modello,
  addestramento, valutazione, uso. Le tre centrali si ripetono in ciclo, e lì
  si concentra il tempo.
- Costruire un problema con risposta nota (dati generati da una formula) è il
  modo più rapido per verificare che l'intero procedimento funzioni.
- Loss e ultimo strato si scelgono in base al tipo di problema:
  `MSELoss`/`L1Loss` per la regressione, `BCEWithLogitsLoss` per il sì/no,
  `CrossEntropyLoss` per le $K$ classi; le ultime due richiedono i logit.
- Nel ciclo di miglioramento si cambia un fattore alla volta: dati, durata,
  capacità, learning rate, regolarizzazione, architettura. Il learning rate è
  di solito il più sensibile, e il range test ne indica l'intervallo utile, non
  il valore in cui la loss esplode.
- Prima di ottimizzare qualunque cosa si verifica che il modello riesca a
  sovradattare un batch di dieci esempi. Se non ci riesce, con un learning rate
  ordinario e senza regolarizzazione, la causa è quasi sempre un bug e non un
  iperparametro.
- Per predire su dati nuovi servono tre condizioni (device, dtype, shape)
  e due interruttori (`eval()`, `no_grad()`).
```
`````

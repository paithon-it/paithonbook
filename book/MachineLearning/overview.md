---
titolo_ricerca: "Machine learning: come una macchina impara dai dati"
descrizione: "Che cos'è il machine learning: la definizione di Mitchell, i tre
  modi in cui una macchina impara e le tappe di un progetto, dai dati al
  modello."
---
# Machine Learning: imparare dai dati

```{image} ../figures/aperture/machine-learning.png
:class: pt-apertura only-light
:width: 100%
:alt: Due giocatori identici, uno di fronte all'altro, giocano a dama: la stessa figura che gioca contro sé stessa. Sopra la scacchiera un arco di punti accenna alle mosse guardate in anticipo.
```

```{image} ../figures/aperture/machine-learning-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Due giocatori identici, uno di fronte all'altro, giocano a dama: la stessa figura che gioca contro sé stessa. Sopra la scacchiera un arco di punti accenna alle mosse guardate in anticipo.
```

Nel 1959 Arthur Samuel, un ingegnere dell'IBM, pubblicò un articolo dal titolo
modesto, *Some Studies in Machine Learning Using the Game of Checkers*
{cite}`samuel1959some`, che oggi appare profetico. Samuel aveva scritto un
programma per la dama che, giocando contro sé stesso, arrivò a giocare meglio
del suo autore. Nessuno gli aveva insegnato, una per una, le mosse giuste: il
programma le ricavava dall'esperienza.

Un programma che gioca contro sé stesso non ha un maestro che gli indichi la
mossa giusta. Il programma di Samuel procedeva perciò in un altro modo:
assegnava un voto alla posizione che aveva davanti, guardava qualche mossa più
avanti e correggeva quel voto, avvicinandolo al voto della posizione futura. A
fare da maestro era dunque la sua stessa valutazione, calcolata qualche mossa
più avanti, dove si vede meglio come andrà la partita.

Nel procedimento entrava comunque un'informazione esterna. Una delle voci che
componevano il voto era il numero di pezzi in più o in meno rispetto
all'avversario: Samuel ne fissava a mano il peso, e il programma non lo
modificava. Guardando avanti, inoltre, il programma vedeva le catture, che
cambiano proprio il numero dei pezzi. Ripetuta per tutta la partita e per
tutte le partite, la correzione trasforma il voto in un giudizio affidabile
su quali posizioni siano favorevoli. Da questa idea nascerà
l’**apprendimento per differenze temporali** (*temporal difference learning*),
trattato per intero nella sezione sul {doc}`Q-learning
</ReinforcementLearning/q-learning>`.

In quell'articolo del 1959 compare, per una delle prime volte, l'espressione
*machine learning*, che indica la capacità di un calcolatore di migliorare in
un compito senza essere riprogrammato a mano. In questo capitolo vediamo che
cosa significa, in termini precisi, che un programma «impara». Cominciamo dal
confronto con la programmazione tradizionale e dalla definizione di Mitchell;
distinguiamo poi i tre modi principali di apprendere e descriviamo il ciclo di
lavoro di un progetto. Chiudiamo con i dati in tabella, sui quali i metodi
classici restano competitivi con le reti neurali. Il {doc}`capitolo di
matematica </Matematica/overview>` si era chiuso su un punto d'arrivo, la
matematica di un modello linguistico; qui torniamo all'origine dell'idea.

## Scrivere le regole, o farle emergere

Per capire che cosa il machine learning ha di nuovo, il modo più semplice è
confrontarlo con la programmazione tradizionale.

`````{tab} Elementare

Nella programmazione tradizionale sei tu a scrivere le regole. Per un filtro
antispam, ad esempio, potresti stabilire che «se l'email contiene la parola
*vincita*, va segnalata come spam» e che «se il mittente è sconosciuto, è
sospetta». Ogni regola va pensata, scritta e corretta a mano. Il sistema
funziona finché chi invia lo spam non cambia metodo: a quel punto le regole
non valgono più, e bisogna ricominciare da capo.

Il machine learning procede in senso inverso. Raccogli migliaia di email già
**etichettate**, cioè contrassegnate come «spam» o «non spam», e le fornisci al
programma. Il programma cerca in questi esempi le regolarità: quali parole,
quali mittenti, quali combinazioni ricorrono nelle email di spam. Le regole,
quindi, *emergono* dagli esempi, senza che nessuno le scriva.

Le regole ottenute in questo modo devono però valere anche fuori dalla
raccolta. Le email che hai dato al programma sono già state smistate a mano, e
smistarle una seconda volta non servirebbe a nessuno: [ciò che serve è che il
programma classifichi correttamente la prossima email, quella che nella
raccolta non c'era]{.pt-matita}.

`````

`````{tab} Superiore

Nella programmazione tradizionale il programmatore conosce la funzione $f$ che
trasforma l'input nell'output, e la scrive esplicitamente nel codice:
$\text{output} = f(\text{input})$. Le regole, in questo caso, sono note *a
priori*.

Nel machine learning, invece, $f$ è ignota. Disponiamo di un insieme di coppie
input-output osservate, e cerchiamo una funzione $f_\theta$, scelta in una
famiglia parametrizzata da $\theta$, che riproduca bene queste coppie e che,
soprattutto, **generalizzi** a input mai visti. Il compito, pertanto, non
consiste più nello *scrivere* $f$, ma nello *stimare* i parametri $\theta$ a
partire dai dati: il [codice resta fisso, e con l'esperienza cambiano i numeri
contenuti in $\theta$]{.pt-matita}.

`````

Il procedimento con cui il programma ricava la regola dagli esempi si chiama
addestramento. Il suo risultato è il **modello**, cioè la funzione $f_\theta$:
la regola insieme ai suoi **parametri** $\theta$. I parametri sono numeri
regolabili, e sono i dati a fissarne il valore. Nel filtro antispam, ad
esempio, $\theta$ contiene i numeri che stabiliscono quanto pesano la parola
«vincita» o un mittente sconosciuto, mentre il codice che usa questi numeri
resta lo stesso. Da un metodo all'altro cambiano le tecniche con cui si
trovano i valori di $\theta$ e le caratteristiche dell'input che vengono
esaminate; in nessun metodo, tuttavia, la regola viene scritta a mano.

## Che cosa vuol dire "imparare": la definizione di Mitchell

La definizione operativa più citata è quella che Tom Mitchell dà nel manuale
*Machine Learning*, del 1997 {cite}`mitchell1997machine`. Il suo pregio è che
si può verificare: permette di stabilire in quali casi un programma impara e
in quali no.

`````{tab} Elementare

Un programma impara se, facendo pratica, diventa più bravo in un compito, e se
questo «più bravo» si può misurare. Per stabilirlo servono quindi tre elementi:

- il **compito**, cioè che cosa il programma deve fare (giocare a dama);
- l’**esperienza**, cioè ciò su cui fa pratica (le partite giocate);
- la **misura**, cioè il modo in cui si contano i progressi (la percentuale di
  partite vinte).

Il programma di Samuel, ad esempio, man mano che accumulava partite diventava
più bravo, cioè ne vinceva una quota maggiore. Se dopo mille partite avesse
continuato a vincerne la stessa quota di prima, non avrebbe imparato niente,
per quante ne avesse giocate: [conta che la misura migliori, non il tempo
passato al tavolo]{.pt-matita}.

I tre elementi non riguardano soltanto la dama. Puoi sostituirli con altri: al
posto del compito metti il riconoscimento di una firma falsa, al posto
dell'esperienza le firme già controllate una per una, al posto della misura
gli errori su cento firme nuove. La domanda resta la stessa: gli errori
diminuiscono man mano che aumentano le firme controllate? Il criterio si
applica quindi a un programma qualunque, senza bisogno di sapere come è fatto
al suo interno.

`````

`````{tab} Superiore

La definizione di Mitchell è la seguente: un programma apprende da
un'esperienza $E$, rispetto a una classe di compiti $T$ e a una misura di
prestazione $P$, se la sua prestazione sui compiti in $T$, misurata da $P$,
migliora con l'esperienza $E$.

- $T$ (*task*) è il problema da risolvere, ad esempio classificare le email.
- $E$ (*experience*) sono i dati da cui il programma apprende, ad esempio $m$
  email etichettate.
- $P$ (*performance*) è una metrica scalare, ad esempio l'accuratezza sul
  test.

La formulazione è volutamente astratta: non nomina né le reti neurali né gli
alberi di decisione, e vale quindi per qualunque algoritmo di apprendimento.
Se all'aumentare di $E$ la prestazione $P$ non migliora, non c'è
apprendimento. Affinché la condizione sia vincolante, tuttavia, [$P$ va
misurata su esempi che non fanno parte di $E$]{.pt-matita}. Consideriamo
infatti una tabella che si limita a memorizzare le coppie già viste: se la si
valuta su quelle stesse coppie, la sua prestazione migliora con l'esperienza,
benché la tabella non abbia imparato nulla.

`````

## Tre modi di imparare

Secondo il tipo di esperienza di cui il programma dispone, il machine learning
si divide in tre grandi famiglie, che nella letteratura di ricerca prendono il
nome di *paradigmi*.

**Apprendimento supervisionato** (*supervised learning*). Ogni esempio è
accompagnato dalla risposta giusta, detta **etichetta**, come nel filtro
antispam, e il modello impara a prevedere l’*output* a partire dall’*input*.
Se l'output è una categoria (spam o non spam, gatto o cane) si parla di
**classificazione**. Se invece è un numero che può assumere qualunque valore
intermedio, come il prezzo di una casa in funzione dei metri quadri, si parla
di **regressione**. A distinguere i due casi sono i valori intermedi: a metà
fra due prezzi c'è un altro prezzo, mentre fra «gatto» e «cane» non c'è una
categoria intermedia.

`````{tab} Elementare

In una raccolta di esercizi, a fianco di ogni esercizio c'è la soluzione. Chi
studia su questa raccolta prova prima a rispondere da solo, poi scopre il
riquadro con la soluzione e vede di quanto ha sbagliato. Per ogni esercizio
ottiene così un numero: lo **scarto** fra la sua risposta e quella giusta.

Un singolo scarto, però, dice poco: ciò che conta è la media degli scarti su
tutta la raccolta. Ad esempio, se in cinque esercizi gli scarti sono di 2, 0,
1, 0 e 2 punti, il totale è di 5 punti, cioè in media 1 punto a esercizio. Chi
studia cerca di far scendere questa media. Un modo di rispondere che indovina
esattamente un solo esercizio e sbaglia di molto gli altri quattro fa salire
la media, e quindi vale di meno, anche se in quell'esercizio è perfetto. Fra
due modi di rispondere, perciò, si sceglie quello con la media più bassa.

Le «soluzioni a fianco» sono le etichette. Senza di esse non ci sarebbe niente
con cui misurare lo scarto, e questo tipo di apprendimento non potrebbe
funzionare. La raccolta, infine, si studia in vista degli esercizi che ancora
non ci sono, quelli che arriveranno senza la soluzione a fianco: è su quelli
che si vede se chi ha studiato ha imparato.

`````

`````{tab} Superiore

Sia dato un insieme di addestramento
$\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^{m}$, dove $\mathbf{x}^{(i)}$ è il
vettore delle feature dell'esempio $i$-esimo e $y^{(i)}$ è la sua etichetta.
Si cerca la funzione $f_\theta$ che minimizza una **funzione di costo** (o
*loss*), cioè una funzione che penalizza le previsioni sbagliate:

$$
\theta^\star = \arg\min_{\theta}\ \frac{1}{m}\sum_{i=1}^{m}
\ell\!\left(f_\theta(\mathbf{x}^{(i)}),\, y^{(i)}\right).
$$

Nella formula, $f_\theta(\mathbf{x}^{(i)}) = \hat{y}^{(i)}$ è la previsione
del modello, e $\ell$ misura la sua distanza dal valore vero $y^{(i)}$. La media
dei valori di $\ell$ su tutti gli esempi è la loss sull'intero insieme,
indicata con $\mathcal{L}$. L'addestramento supervisionato consiste, in
definitiva, nel risolvere questo problema di minimizzazione. Alla
minimizzazione si affiancano due tecniche: la regolarizzazione, che aggiunge
alla loss una penalità, e la validazione, che stima l'errore su dati nuovi,
cioè la grandezza di interesse.

`````

**Apprendimento non supervisionato** (*unsupervised learning*). In questo caso
le etichette non ci sono: il modello riceve soltanto gli input, e deve
scoprire da sé una struttura nascosta. L'esempio classico è il **clustering**:
i clienti di un negozio vengono raggruppati in segmenti di clienti simili,
senza sapere in anticipo quali segmenti esistano.

Rientrano in questa famiglia anche la **riduzione della dimensionalità**
(*dimensionality reduction*) e il **rilevamento di anomalie** (*anomaly
detection*) senza esempi etichettati. La prima consiste nel descrivere ogni
esempio con meno numeri, conservando il più possibile l'informazione che
contiene; il secondo individua, ad esempio, una transazione che non somiglia
alle altre. Le «dimensioni» sono le colonne della tabella in cui si
organizzano i dati, una per caratteristica; la {doc}`sezione
sull'apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>` spiega perché si chiamano
così.

**Apprendimento per rinforzo** (*reinforcement learning*). Qui non ci sono
etichette, e non c'è nemmeno una raccolta di esempi fissata in partenza. C'è
un **agente**, cioè un programma (non una persona) che compie azioni in un
**ambiente** e riceve, di tanto in tanto, una **ricompensa**. Procedendo per
tentativi, l'agente impara la strategia che massimizza la ricompensa nel
tempo.

È in questo modo che AlphaGo, il programma del laboratorio DeepMind, imparò
nel 2016 a battere i campioni del Go, un antico gioco da tavolo orientale. Per
la precisione, quella prima versione studiò anche partite giocate da esseri
umani, usate come esempi etichettati, mentre la versione dell'anno successivo
imparò soltanto giocando contro sé stessa. Il programma di dama di Samuel è un
antenato di AlphaGo: giocava contro una copia di sé stesso e, dopo ogni mossa,
avvicinava la valutazione della posizione a quella che otteneva guardando
qualche mossa più avanti. Nel programma di Samuel, però, non c'erano né una
ricompensa esplicita né un trattamento speciale della vittoria.

I confini fra le tre famiglie, tuttavia, non sono netti. Lo mostra
l'apprendimento auto-supervisionato, con cui si addestrano i modelli
linguistici: le etichette si ricavano dai dati stessi (ad esempio, la parola
successiva di un testo), e la loss, cioè il numero che misura l'errore, è
quella di un problema supervisionato. L'argomento è trattato per esteso nel
{doc}`capitolo sull'auto-supervisione </AutoSupervisione/overview>`.

## Dall'idea al modello: il flusso di un progetto

L'addestramento di un modello è soltanto uno dei passaggi di un progetto di
machine learning. I passaggi formano un ciclo ({numref}`fig-workflow-ml`),
perché i risultati della valutazione indicano a quale passaggio tornare per
migliorare il modello.

```{figure} ../figures/workflow-ml.svg
:name: fig-workflow-ml
:alt: Cinque blocchi in fila (Dati, Feature, Modello, Valutazione, Deploy) collegati da frecce; una freccia di feedback torna dalla Valutazione alle Feature.
:width: 95%

Il flusso tipico di un progetto ML. Dopo la valutazione, fatta su dati tenuti da
parte, si torna quasi sempre indietro a rivedere le feature, e si ricomincia con
un'altra iterazione.
```

I passaggi, nell'ordine, sono i seguenti.

1. **Dati**: si raccolgono gli esempi e li si ripulisce dai valori mancanti,
   dai duplicati e dagli errori. Questa fase è spesso la più lunga e la più
   ingrata dell'intero progetto. Di solito i dati si organizzano in una
   tabella, con una riga per ogni esempio e una colonna per ogni grandezza
   misurata.
2. **Feature**: un modello non legge un'email, ma esegue calcoli su numeri. Le
   **feature** (in italiano *caratteristiche*) sono i numeri con cui si
   descrive ogni esempio, e corrispondono alle colonne della tabella. Di
   un'email, ad esempio, si possono considerare il numero di parole, il numero
   di punti esclamativi, quante volte compare la parola «vincita» e se il
   mittente è in rubrica. Sono quattro numeri, e per il modello l'email è
   fatta soltanto di questi. Nel machine learning classico a scegliere le
   feature è chi progetta il sistema, e se le feature cambiano, cambia anche
   la risposta del modello. Le reti profonde, tema del {doc}`capitolo sulle
   reti neurali </RetiNeurali/overview>`, le ricavano invece in parte dai dati
   grezzi.
3. **Modello**: si decide innanzitutto quale *forma* dare al modello (una
   retta? un albero di domande? una rete?), e poi lo si addestra sui dati. Un
   modello contiene dei numeri regolabili, i **parametri**, indicati tutti
   insieme con $\theta$, e **addestrare** un modello significa modificarli
   finché non sbaglia il meno possibile sui dati. Anche l'errore si misura con
   un numero, la **loss** (in italiano *perdita*), definita come la media, su
   tutti gli esempi, della penalità assegnata a ciascuna risposta sbagliata.
   Poiché la loss dipende dai parametri, la si scrive $\mathcal{L}(\theta)$.
   In sintesi, la forma si sceglie prima, l'addestramento trova i numeri, e il
   «modello» in senso stretto è il risultato delle due cose insieme.
4. **Valutazione**: si misurano le prestazioni del modello su dati mai visti
   durante l'addestramento. Gli esempi già usati non servono a questo scopo:
   su di essi un modello può ottenere un errore bassissimo limitandosi a
   riprodurli, e quell'errore non dice nulla su come il modello si comporterà
   con un'email nuova. Ciò che interessa è l'errore sui dati mai visti, il
   cosiddetto **errore di generalizzazione** (*generalization error*).
5. **Deploy**: se i risultati sono convincenti, si mette il modello in
   produzione, cioè lo si fa lavorare con utenti veri e con i dati che
   arrivano ogni giorno. Anche in produzione il modello va sorvegliato, perché
   i dati reali cambiano nel tempo.

Il primo tentativo non è quasi mai quello buono, e per questo motivo [la
freccia di ritorno conta più delle altre]{.pt-matita}. Si osserva in quali
casi il modello sbaglia sui dati tenuti da parte per la valutazione, si
modificano le feature o il modello e si ricomincia. La {doc}`sezione su
overfitting e validazione </MachineLearning/overfitting-validazione>`
stabilisce quali dati si debbano usare per la valutazione.

`````{tab} Elementare

In pratica l’**addestramento** (in inglese *training*, la parola che si sente
più spesso) richiede pochissime righe di codice, se si usa una **libreria**,
cioè una raccolta di strumenti già pronti, scritti da altri. Per addestrare
un modello e per usarlo bastano allora due istruzioni: `.fit()` fa imparare
il modello dai dati, `.predict()` gli fa prevedere la risposta per casi
nuovi. La libreria dell'esempio si chiama scikit-learn.

`````

`````{tab} Superiore

Il metodo `fit` cerca i parametri che rendono piccola la loss sugli esempi di
addestramento, e lo fa in modo esatto o approssimato a seconda del modello.
L'albero di decisione dell'esempio procede in modo approssimato: costruisce le
domande una alla volta, senza tornare su quelle già scelte, e a ogni passo
sceglie la domanda che riduce di più una misura di impurità (per default
l'indice di Gini), che svolge il ruolo della loss. Il metodo `predict` applica
poi la funzione $f_{\theta^\star}$ appresa. La separazione tra dati di
addestramento e dati di test serve a stimare l'errore di generalizzazione, e
non a misurare quanto bene il modello ricordi gli esempi già visti.

`````

```python
from sklearn.tree import DecisionTreeClassifier   # un albero di decisione,
                                                  # cioè una catena di domande
                                                  # sì/no: lo vediamo fra poco

# X_train: le feature di ogni esempio, y_train: l'etichetta da prevedere.
# Per convenzione le X sono maiuscole (una tabella) e le y minuscole (una
# sola colonna di risposte); X_test sono gli esempi tenuti da parte.
modello = DecisionTreeClassifier()
modello.fit(X_train, y_train)       # training: il modello impara dai dati
y_pred = modello.predict(X_test)    # previsione su dati mai visti in training
```

## Dati tabellari: dove il machine learning classico resta competitivo

Nei gruppi di lavoro con poca esperienza si ripete spesso la stessa scena. Il
problema da risolvere è, ad esempio, prevedere quali clienti abbandoneranno un
servizio, a partire da una tabella che di ogni cliente riporta l'età, i
contratti, i consumi e i reclami. Qualcuno propone subito una rete neurale
profonda, perché è il metodo di cui parlano tutti. Dopo due settimane di messa
a punto, la rete raggiunge a stento il risultato di un **gradient boosting**,
cioè di una serie di modelli piccoli e semplici disposti in sequenza, ciascuno
dei quali corregge gli errori del precedente. Un collega scettico aveva
addestrato quel gradient boosting in dieci minuti, senza modificare nemmeno
un'impostazione.

```{figure} ../figures/ml-classico-batte-deep-learning.svg
:name: fig-tabellari-vs-non-strutturati
:alt: "Due domini affiancati. A sinistra i dati tabellari, righe e colonne con significati eterogenei, dove i metodi classici basati su alberi restano competitivi. A destra i dati non strutturati, immagini, audio e testo, dove il deep learning domina perché le caratteristiche utili vanno costruite e non sono già nelle colonne."
:width: 100%

I metodi migliori cambiano da un dominio all'altro. A sinistra i dati già in
tabella, dove le colonne *sono già* le caratteristiche buone; a destra le foto,
il suono e il testo, dove le caratteristiche vanno ricavate dai puntini di
un'immagine o dall'onda di un suono, e le reti profonde sono oggi il metodo di
riferimento.
```

Il confine di cui quel gruppo non ha tenuto conto è rappresentato nella
{numref}`fig-tabellari-vs-non-strutturati`.

`````{tab} Elementare

Sullo schermo c'è la tabella dei clienti. Ogni riga è una persona, e le
colonne ne riportano l'età, il codice postale, il reddito annuo, i giga
consumati il mese scorso e i reclami aperti. La colonna del codice postale sta
accanto a quella del reddito, ma questa vicinanza non significa niente, perché
le due colonne hanno unità, scale e significati diversi. Le colonne si possono
infatti scambiare di posto senza che la tabella dica qualcosa di diverso. La
loro disposizione non conta: sono colonne «senza geografia».

In una fotografia, al contrario, la geografia c'è: due puntini vicini
appartengono allo stesso occhio, e rimescolare i puntini sfigura il volto. Lo
stesso vale per una frase, in cui le parole hanno un ordine, e spostarne una
cambia chi fa che cosa. Le reti profonde hanno cambiato ciò che si può fare
con le immagini, i suoni e il linguaggio proprio perché sono costruite per
sfruttare questa geografia. Alcuni loro componenti sono fatti apposta per
esaminare i puntini vicini, altri per capire quali parole si riferiscono a
quali altre. Davanti alla tabella dei clienti, però, questi componenti non
trovano niente da sfruttare, e il vantaggio delle reti scompare.

I modelli semplici che il collega scettico ha messo in fila procedono una
domanda alla volta: «i giga consumati sono più di ottanta?», poi «il contratto
è ancora attivo?», poi «il codice postale è di Milano?», e così via fino ad
arrivare a una risposta. Una catena di domande di questo tipo, ciascuna con
risposta sì o no e ciascuna su una sola colonna, si chiama **albero di
decisione**. Il fatto che le colonne abbiano unità e scale diverse non crea
all'albero alcun problema, perché l'albero non le mescola mai fra loro.

Il comportamento dei clienti, inoltre, cambia di colpo. Supponiamo che una
promozione regali dei giga a chi ricarica da cinquanta euro in su. Chi si
ferma a quarantanove euro e novanta non riceve i giga in regalo, chi arriva a
cinquanta euro e un centesimo li riceve. Così, di due clienti quasi identici,
uno rinnova e l'altro se ne va. Una rete neurale tende a tracciare curve
morbide, e arrotonda un salto di questo genere: di conseguenza sbaglia
soprattutto sui clienti vicini alla soglia. L'albero, al contrario, riproduce
il salto in modo netto, perché la sua domanda è già «la ricarica arriva a
cinquanta euro?», e può mettere più soglie come questa, una dopo l'altra.

Nella stessa tabella, poi, parecchie colonne non dicono niente sul problema:
il codice interno del cliente, la data in cui la riga è stata inserita, un
campo che qualcuno ha smesso di compilare due anni fa. La rete usa tutte le
colonne, comprese queste, e dal rumore che contengono ricava qualcosa che
scambia per un segnale. L'albero, invece, a ogni passo sceglie una sola
colonna, quella che separa meglio i clienti che restano da quelli che se ne
vanno. Una colonna muta, che non separa bene niente, di solito perde il
confronto con le colonne che contano, e non viene scelta. Quando le righe sono
poche e le colonne mute moltissime può capitare che qualcuna venga scelta per
caso; anche allora, però, l'albero ne risente meno di una rete, che le usa
tutte.

Il confronto fra alberi e reti è stato ripetuto nel 2022 su decine di tabelle
reali, concedendo ai due tipi di modello lo stesso numero di tentativi di
messa a punto. Gli alberi sono risultati migliori su tabelle come quella
dell'esempio, intorno alle diecimila righe. Su tabelle più grandi il divario
tendeva a ridursi, mentre su quelle più piccole il confronto non era stato
fatto; da allora, inoltre, sono arrivati modelli pre-addestrati che dichiarano
di essere migliori sulle tabelle piccole. Una rete profonda, d'altra parte, sa
costruire da sola le caratteristiche utili a partire dai dati grezzi, cosa che
un albero non sa fare; per riuscirci, però, ha bisogno di moltissimi esempi.

C'è infine il costo di esercizio: il collega ha addestrato il suo modello sul
portatile, e per metterlo in servizio non servono macchine speciali. Per
questo motivo, prima di adottare una rete profonda, [conviene costruire il
modello semplice e regolarlo bene]{.pt-matita}: molto spesso basta quello.

`````

`````{tab} Superiore

Che sui dati tabellari i metodi classici restino competitivi è stato
verificato su decine di dataset. Grinsztajn, Oyallon e Varoquaux (NeurIPS
2022) {cite}`grinsztajn2022why` hanno confrontato modelli ad albero e reti
neurali su 45 dataset tabellari. Sui dataset di dimensione media, intorno ai
diecimila esempi, i modelli ad albero restavano superiori anche a parità di
ricerca degli **iperparametri**, cioè delle scelte che si fissano a mano prima
dell'addestramento. Il confronto, tuttavia, risale a quell'anno: da allora
sono comparsi alcuni modelli pre-addestrati su dati sintetici, come TabPFN
{cite}`hollmann2025tabpfn`, che dichiarano di superare, sotto i diecimila
esempi, i metodi precedenti, boosting compresi.

Le ragioni individuate, di natura strutturale, spiegano il risultato del 2022
e restano utili per capire quali difficoltà una rete incontra su una tabella.

1. Le reti hanno un *bias induttivo* verso le funzioni regolari, mentre nei
   dati tabellari il target è spesso una funzione irregolare a tratti, cioè
   proprio il tipo di funzione che una serie di split assiali approssima bene.
2. Le reti sono più sensibili degli alberi alle feature non informative, di
   cui una tabella reale abbonda. Un albero, infatti, sceglie a ogni nodo la
   divisione che riduce di più una misura di impurità; le colonne senza
   relazione con il target vengono quindi scelte di rado nei nodi alti, anche
   se, quando gli esempi per nodo sono pochi, qualcuna viene scelta per caso.
3. L'addestramento di un MLP con la discesa del gradiente, a partire da pesi
   con simmetria sferica (ad esempio gaussiani indipendenti con la stessa
   varianza), è invariante per rotazione. Ciò significa che, se si ruotano le
   colonne con una matrice ortogonale, le previsioni ottenute restano invariate
   in distribuzione. La procedura, pertanto, non può sfruttare la base in cui
   la tabella è scritta (con Adam, che riscala ogni coordinata separatamente,
   l'invarianza non è più esatta). Una tabella, al contrario, possiede una base
   naturale, formata da colonne con significati diversi, che una mescolanza
   lineare delle colonne cancellerebbe. Si osserva infatti che, dopo una
   rotazione casuale delle colonne, l'ordine fra alberi e reti si inverte; fra
   le reti confrontate, solo il ResNet (un MLP con connessioni residue) risulta
   insensibile alla rotazione {cite}`grinsztajn2022why`. Questa ragione è
   legata alla precedente: una procedura invariante per rotazione richiede, nel
   caso peggiore, un numero di esempi che cresce almeno linearmente con il
   numero di feature irrilevanti {cite}`ng2004feature`.

Ne segue un'indicazione pratica: poiché [un gradient boosting si addestra in
pochi minuti su CPU e va in produzione senza GPU]{.pt-matita}, prima di
adottare il deep learning conviene disporre di una **linea di base**
(*baseline*) classica e ben calibrata, che spesso basta.

`````

Il machine learning classico si studia per primo perché i suoi concetti
fondamentali e le sue operazioni valgono anche per le famiglie di modelli che
seguono, nelle quali cambia, semmai, la grandezza misurata dalla loss. I
concetti sono quattro (modello, feature, parametri, loss), e le operazioni
sono due (addestrare un modello e valutarlo su dati mai visti). Il primo passo
è l’{doc}`apprendimento supervisionato
</MachineLearning/apprendimento-supervisionato>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Nel machine learning le regole non si scrivono: si forniscono al programma
  migliaia di esempi già etichettati (le email contrassegnate come «spam» o
  «non spam»), e le regole emergono dai dati.
- Nei confronti fatti fino al 2022 su tabelle intorno alle diecimila righe gli
  alberi ottenevano risultati migliori delle reti profonde. Una ragione è che
  fra le colonne di una tabella non c'è quella vicinanza che le reti sanno
  sfruttare fra i puntini di una foto o fra le parole di una frase. Modelli
  pre-addestrati più recenti dichiarano di aver ribaltato il risultato sulle
  tabelle piccole.
- Quattro concetti (modello, feature, parametri, loss) e due operazioni
  (addestrare, e valutare su dati mai visti) valgono per tutti i modelli.
- Secondo Mitchell, un programma impara se, facendo pratica, diventa più bravo
  in un compito, e se questo «più bravo» si può misurare: servono il compito,
  l’esperienza e la misura.
- I modi di imparare sono tre: con le soluzioni a fianco (supervisionato);
  senza etichette, cercando una struttura nascosta (non supervisionato); per
  tentativi e ricompense (per rinforzo).
- Il flusso di un progetto (dati, feature, modello, valutazione, deploy) è un
  ciclo: dopo la valutazione si torna indietro, e si ricomincia.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Nel machine learning le regole non si scrivono: si forniscono degli esempi,
  e le regole emergono dai dati. In termini formali, si stimano i parametri
  $\theta$ minimizzando una loss $\mathcal{L}$ sugli esempi osservati.
- Nel confronto di Grinsztajn et al. (2022), su dati tabellari di dimensione
  media, dell'ordine dei diecimila esempi, i modelli ad albero restavano
  superiori alle reti anche a parità di ricerca degli iperparametri
  {cite}`grinsztajn2022why`. Modelli pre-addestrati più recenti dichiarano di
  aver ribaltato il risultato sotto i diecimila esempi.
- Le ragioni sono strutturali: il bias induttivo delle reti verso le funzioni
  regolari, mentre i target tabellari sono spesso irregolari a tratti; la
  maggiore sensibilità delle reti alle feature non informative; l'invarianza
  per rotazione del loro addestramento, dannosa dove una mescolanza lineare
  delle colonne cancella il significato di ciascuna.
- Secondo Mitchell, un programma impara se la sua prestazione $P$ su un
  compito $T$ migliora con l'esperienza $E$; perché la condizione sia
  vincolante, $P$ va misurata su esempi che non fanno parte di $E$.
- I paradigmi sono tre: supervisionato (dati etichettati), non supervisionato
  (struttura nascosta, senza etichette), per rinforzo (agente e ricompense).
- Il flusso di un progetto (dati, feature, modello, valutazione, deploy) è un
  ciclo: dopo la valutazione si torna indietro, e si itera.
```

`````

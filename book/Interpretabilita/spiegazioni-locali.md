---
titolo_ricerca: "LIME, SHAP e controfattuali: spiegare una predizione"
descrizione: "Come si spiega una singola predizione: LIME, i valori di Shapley,
  SHAP, i controfattuali e gli anchor, con i valori di Shapley calcolati da
  zero."
---
# Spiegazioni locali: LIME, SHAP e controfattuali

Nel 1953 **Lloyd Shapley**, un giovane matematico che stava finendo il
dottorato a Princeton, si pose una domanda che non aveva nulla a che fare con
l'intelligenza artificiale: se un gruppo di persone collabora a un'impresa e ne
ricava un guadagno, come si divide il merito «in modo equo» fra chi ha
partecipato? La domanda non è banale, perché i partecipanti non pesano tutti
allo stesso modo: alcuni contano più degli altri, alcuni contano soltanto in
combinazione con altri, e non basta guardare che cosa fa ciascuno da
solo. Shapley rispose fissando pochi requisiti che a chiunque sembrano
ragionevoli, e dimostrando che un solo modo di dividere il guadagno li rispetta
tutti. Nel 2012 avrebbe vinto il premio Nobel per l'economia, ma per un altro
filone dei suoi studi. Non poteva immaginare che, più di sessant'anni dopo,
questa sua formula sarebbe diventata uno degli strumenti più usati per spiegare
la singola decisione di una rete neurale.

L'importanza delle feature risponde a una domanda globale: da quali colonne dei
dati dipende il modello, *in media*? Chi si vede negare un prestito, però, non
chiede una media: vuole sapere perché è stata respinta *la sua* domanda. Una
domanda di questo tipo si dice **locale**, perché riguarda una sola risposta
del modello e non il suo comportamento complessivo. I modi più diffusi di
risponderle sono tre: LIME, SHAP e le spiegazioni controfattuali. A questi si
aggiungono due forme di spiegazione abbastanza diverse dai primi tre da
meritare un paragrafo ciascuna: la regola, che dice quali condizioni bastano
perché la risposta resti la stessa, e l'elenco di ciò che manca, cioè di quello
che, se ci fosse, cambierebbe la risposta.

## Perché proprio *questa* risposta

`````{tab} Elementare

Torniamo al modello che decide i prestiti, e supponiamo che abbia respinto la
domanda di Maria. A Maria non serve sapere che «in generale il reddito conta
molto»: è una statistica sul modello, non una risposta sul suo caso. Maria
vuole sapere che cosa, *nella sua pratica*, ha spinto il modello verso il no
(il reddito? i debiti in corso? un ritardo di pagamento di due anni fa?) e, se
possibile, quanto ha pesato ciascuna di queste cose.

È la stessa differenza che c'è fra chiedere «come giudica in media questo
professore?» e chiedere «perché ha dato a *me* questo voto?». La prima domanda
chiede una spiegazione globale, che riguarda il modello intero; la seconda una
spiegazione locale, che riguarda una singola risposta.

Un modello può essere troppo intricato per capirlo tutto insieme, e restare
tuttavia semplice *attorno a un punto*. Succede lo stesso con una strada di
montagna piena di curve: guardata da vicino, per pochi metri, sembra dritta.
Quel tratto dritto descrive la strada soltanto lì, e dieci tornanti più avanti
non dice più niente; d'altra parte nessuno gli chiede di farlo. Su questa idea,
«complicato ovunque, semplice qui accanto», si basa il primo degli strumenti
per rispondere a Maria.

`````

`````{tab} Superiore

Formalmente, una spiegazione locale riguarda il valore del modello $f$ in un
intorno del punto $\mathbf{x}_0$, e non la funzione $f$ sull'intero dominio. La
motivazione è geometrica. La superficie decisionale di un modello complesso può
essere inintelligibile su scala globale e tuttavia regolare su scala locale,
cioè ben approssimabile da un modello semplice in un intorno abbastanza piccolo
di $\mathbf{x}_0$. Accade lo stesso a una funzione differenziabile, che
localmente si approssima con il suo piano tangente. Ne segue il criterio di
qualità, la fedeltà locale, già introdotto in {doc}`Aprire la scatola
nera </Interpretabilita/overview>`: una spiegazione è buona se il surrogato
interpretabile concorda con $f$ sui punti campionati vicino a $\mathbf{x}_0$, e
non pretende di valere lontano da lì. Cambia anche l'oggetto restituito. Non si
ottiene più una classifica di feature valida ovunque, ma un vettore di
attribuzioni $\phi_j$ specifiche di $\mathbf{x}_0$, una per feature, che dicono
quanto ciascuna feature ha spinto *questa* predizione sopra o sotto un valore
di riferimento.

`````

## LIME: un modello semplice, ritagliato attorno al punto

Il primo strumento è **LIME** (*Local Interpretable Model-agnostic
Explanations*), proposto nel 2016 da Marco Tulio Ribeiro, Sameer Singh e Carlos
Guestrin {cite}`ribeiro2016why`. Sono gli stessi autori dell'esperimento sul
riconoscitore di lupi che in realtà guardava la neve, raccontato in
{doc}`Aprire la scatola nera </Interpretabilita/overview>`. L'idea di LIME è
approssimare il modello, attorno al caso da spiegare e soltanto lì, con un
modello leggibile, il surrogato locale. Del modello vero non si apre niente: lo
si interroga soltanto, come una scatola chiusa.

`````{tab} Elementare

Per capire come il modello ha deciso sul caso di Maria, LIME inventa tante
pratiche finte, i **casi-fantasma**, riempite con numeri plausibili: redditi,
debiti ed età presi da altri clienti o estratti a sorte. Chiede poi al modello
che cosa risponderebbe per ciascuna pratica, e ottiene così una nuvola di casi
inventati, ognuno con la sua risposta.

Su questa nuvola LIME costruisce un modello semplice e leggibile, che risponde
facendo una somma: tanti punti per il reddito, tanti per i debiti, tanti per
l'anzianità di lavoro. Sceglie i punti di ogni voce in modo che la somma
riproduca il più possibile le risposte della nuvola, e cerca di tenerla corta:
fra due somme che vanno ugualmente bene preferisce quella con meno voci.

C'è poi una regola in più, la più importante di tutte:
[i fantasmi più simili alla pratica vera di Maria contano di più nella scelta
della somma, quelli lontani quasi niente]{.pt-matita}. Una somma costruita
così, in cui ogni fantasma conta con un'importanza sua, si dice pesata. Se i
dati stanno in una tabella, tuttavia, i fantasmi non nascono vicini a Maria.
LIME li costruisce estraendo a caso, per ogni casella, un valore fra quelli
degli altri clienti, e per questo i fantasmi si trovano sparsi un po’
dappertutto.

Solo il peso, che fa contare poco quelli lontani, li rende «vicini». E più
caselle ha la pratica, più è raro che un fantasma costruito in questo modo
somigli a Maria in tutte: o la somma si appoggia su pochi fantasmi, gli unici
con un peso non trascurabile, oppure si fanno contare anche quelli meno simili
(è ciò che fa il programma degli autori, se non gli si dice altro), e allora la
spiegazione non riguarda più soltanto i dintorni di Maria.

I punti assegnati alle voci della somma *sono* la spiegazione. Ad esempio: «il
reddito basso ha spinto verso il no di tanto, i debiti di tanto, l'anzianità
di lavoro ha spinto un po’ verso il sì».

Se il modello vero è una strada di montagna, LIME appoggia un righello
sull'asfalto nel punto in cui ti trovi. Il righello non descrive la strada
intera, ma ti dice tutto della salita sotto i tuoi piedi. Sei tu a scegliere
quanto deve essere lungo, e puoi sbagliare in due modi. Se è troppo lungo,
scavalca un tornante e misura una pendenza media che sotto i tuoi piedi non
c'è; se è troppo corto, si appoggia su due sassi soltanto, e basta che uno sia
storto perché il righello penda.

Quando il caso da spiegare è una fotografia e non una pratica, i fantasmi si
costruiscono in un altro modo, e nascono già vicini al caso. L'immagine si
divide in pochi pezzi, e ogni fantasma è la stessa foto con alcuni pezzi
spenti. I pezzi che, una volta spenti, fanno cambiare idea al modello sono
quelli su cui la risposta si appoggiava: le macchie colorate che smascherarono
il riconoscitore di lupi sono nate così.

Prima di fidarsi di LIME, però, bisogna sapere che il procedimento contiene
parecchie scelte, e che i dati non ne suggeriscono nessuna: quanti fantasmi
costruire, quanto largo prendere il «qui vicino» e, se al posto della pratica
di Maria c'è una fotografia, in quali pezzi dividerla prima di spegnerli a
turno. Ognuna di queste scelte sposta i numeri della spiegazione. E poiché i
fantasmi si costruiscono a caso, rilanciando LIME sullo stesso caso si
ottengono numeri un po’ diversi: per questo si dice che il metodo è
**instabile**. Per sapere quanto lo sia, lo si rilancia una decina di volte e
si controlla se in cima alla spiegazione restano sempre le stesse voci.

`````

`````{tab} Superiore

LIME cerca un surrogato $g$ in una classe interpretabile $G$, tipicamente
quella dei modelli lineari sparsi, risolvendo il problema

$$
\xi(\mathbf{x}_0) = \operatorname*{arg\,min}_{g \in G}\;
   \mathcal{L}\big(f, g, \pi_{\mathbf{x}_0}\big) + \Omega(g),
$$

dove $\mathcal{L}$ misura l'infedeltà di $g$ rispetto a $f$, pesata dalla
prossimità $\pi_{\mathbf{x}_0}$, e $\Omega(g)$ penalizza la complessità di
$g$, ad esempio contando le feature con coefficiente non nullo, perché la
spiegazione resti corta.

Un passaggio del paper condiziona tutto il resto: il surrogato $g$ non è
definito nello spazio dell'input, ma su una **rappresentazione interpretabile**
binaria $\{0,1\}^{d'}$, che indica la presenza o l'assenza di $d'$ componenti.
Le componenti sono segmenti contigui di pixel (*superpixel*) per le immagini,
parole per il testo, intervalli di valori per le colonne numeriche. Le
perturbazioni si ottengono spegnendo a caso alcune di queste componenti (sui
dati in tabella ogni valore si estrae a caso, e la componente resta accesa
soltanto se il valore estratto cade nello stesso intervallo di quello vero). È
così che LIME si applica a un'immagine: nell'esperimento dei lupi e degli
husky, la macchia di neve diventata celebre è un gruppo di superpixel accesi, e
non un insieme di pixel scelti uno per uno.

In pratica si campionano dei punti $\mathbf{z}$ e su ciascuno si valuta
$f(\mathbf{z})$, la sola cosa che serve del modello: per questo LIME è
model-agnostic. Ogni campione si pesa poi con un kernel esponenziale
$\pi_{\mathbf{x}_0}(\mathbf{z}) =
\exp\!\big(-d(\mathbf{x}_0, \mathbf{z})^2 / \sigma^2\big)$
che decade con la distanza $d$, e sui campioni pesati si adatta una
regressione lineare. I coefficienti appresi sono le attribuzioni.

La località, però, non interviene dove ci si aspetterebbe. Nell'implementazione
tabellare degli autori, i campioni non vengono generati attorno a
$\mathbf{x}_0$, ma estratti, colonna per colonna, dalla distribuzione del
training set: per default le colonne continue vengono discretizzate in quartili
prima di essere perturbate, e l'opzione `sample_around_instance`, che per
default è falsa, ha effetto soltanto senza la discretizzazione. [A distinguere
i campioni vicini a $\mathbf{x}_0$ da quelli lontani è soltanto il peso
$\pi_{\mathbf{x}_0}$, applicato a valle]{.pt-matita}. Di conseguenza la fedeltà
locale dipende da quanti dei punti generati sull'intero dominio cadono vicino a
$\mathbf{x}_0$, e in alta dimensione questi punti sono pochi. Per default,
però, la larghezza del kernel cresce con la radice del numero di colonne, e con
le colonne discretizzate anche il campione più lontano conserva circa il 41%
del peso massimo: i campioni contano quasi tutti, ma a scapito della località.

Il metodo ha quattro limiti, che vanno dichiarati. Il primo è l’instabilità.
Rieseguire LIME sullo stesso punto può dare coefficienti diversi, perché i
campioni si estraggono ogni volta a caso; e anche a parità di campioni la
spiegazione dipende dalla scelta del kernel. L'instabilità si misura
rilanciando il metodo con semi diversi e confrontando, fra due rilanci, gli
insiemi $\mathcal{K}_1$ e $\mathcal{K}_2$ delle $k$ feature in testa con
l'indice di Jaccard $|\mathcal{K}_1 \cap \mathcal{K}_2| / |\mathcal{K}_1 \cup
\mathcal{K}_2|$. Se l'indice è lontano da $1$, la spiegazione dipende
dall'estrazione dei campioni; aumentarne il numero la stabilizza, ma ogni
campione in più richiede una valutazione del modello in più.

Una richiesta più forte è che punti vicini ricevano spiegazioni vicine.
Alvarez-Melis e Jaakkola la misurano con una stima locale della costante di
Lipschitz della spiegazione $\boldsymbol{\phi}$, cioè con il massimo di
$\lVert \boldsymbol{\phi}(\mathbf{x}_i) -
\boldsymbol{\phi}(\mathbf{x}_j)\rVert_2 / \lVert \mathbf{x}_i - \mathbf{x}_j
\rVert_2$ sui punti $\mathbf{x}_j$ di una piccola palla attorno a
$\mathbf{x}_i$. Trovano che i metodi diffusi per lo più non la soddisfano, e
che quelli basati su perturbazioni, come LIME e SHAP, la soddisfano meno
ancora di quelli basati sul gradiente {cite}`alvarezmelis2018robustness`.

Il secondo limite è la larghezza del vicinato $\sigma$, un iperparametro per
cui non esiste una regola universale. Un intorno troppo ampio linearizza una
zona in cui $f$ non è affatto lineare, e la fedeltà si abbassa; un intorno
troppo stretto lascia troppo pochi campioni informativi.

Il terzo limite è più insidioso, perché non si presenta nemmeno come un
parametro da regolare: la spiegazione dipende da come si è deciso di segmentare
l'input, cioè da quali componenti si accendono e si spengono. Se cambia la
segmentazione cambia anche la spiegazione, e a scegliere la segmentazione è chi
usa lo strumento, che raramente la controlla davvero.

Il quarto e ultimo limite nasce dal campionamento, e vale anche per KernelSHAP,
la stima per campionamento dei valori di Shapley presentata insieme a SHAP. I
punti perturbati cadono in buona parte fuori dal supporto dei dati, e un
modello li può riconoscere. Slack e colleghi {cite}`slack2020fooling`
costruiscono un classificatore che sui dati veri decide in base a un attributo
protetto e sui campioni perturbati risponde con una regola innocua: LIME e, un
po’ meno facilmente, KernelSHAP restituiscono la regola innocua, e l'attributo
protetto sparisce dal primo posto della spiegazione. Un'attribuzione ottenuta
per campionamento certifica il modello sui punti che ha interrogato, non sui
clienti veri. Questi limiti spingono ad affiancare a LIME un metodo con
fondamenti più solidi, sapendo però che l'ultimo dei quattro colpisce anche
quello.

`````

## I valori di Shapley: dividere il merito in modo equo

LIME risponde alla domanda, ma la sua risposta poggia su una lunga catena di
scelte fatte da chi lo usa: quanti casi generare, quanto peso dare a quelli
lontani dal caso da spiegare, come dividere l'ingresso in componenti.
Rilanciandolo sullo stesso caso, poi, si ottengono numeri un po’ diversi.

Serve un metodo in cui il modo di dividere il merito sia fissato in
anticipo da proprietà dichiarate. Lo fornisce la teoria dei giochi cooperativi,
con la formula di Shapley del 1953. Le colonne dei dati sono i giocatori, e il
guadagno da dividere fra loro non è il punteggio che il modello ha dato al
cliente, ma lo scarto fra quel punteggio e la risposta che il modello darebbe
senza sapere niente di lui. Questa risposta di partenza si chiama **risposta
base** (*base value*). La domanda «quanto ha contribuito il reddito a questo
rifiuto?» diventa così la vecchia domanda di Shapley: «quanto merito spetta a
questo giocatore?». Anche qui, però, resta una scelta da fare: che cosa voglia
dire, per il modello, «non sapere niente» di una colonna.

`````{tab} Elementare

I giocatori non agiscono da soli, e contano anche le loro combinazioni. Per
tenere piccolo il calcolo prendiamo due colonne soltanto: il *reddito* e i
*pagamenti passati*, cioè se in passato il cliente ha pagato con puntualità.
Il modello dà a ogni cliente un punteggio da 0 a 100, e sopra i 35 approva il
prestito. Quando non sa niente del nostro cliente parte dalla risposta base,
che vale 10. Se conosce solo il reddito, il punteggio sale a 30; se conosce
solo i pagamenti passati, sale a 20; se conosce entrambe le cose, arriva a 50,
cioè al sì.

Guardiamo prima quanto aggiunge ciascuna colonna da sola. Il reddito porta il
punteggio da 10 a 30, cioè aggiunge 20; i pagamenti lo portano da 10 a 20,
cioè aggiungono 10. In tutto fanno 30, e partendo da 10 ci si aspetterebbe di
arrivare a 40; invece si arriva a 50. Ci sono dieci punti in più che non
appartengono a nessuna delle due colonne, perché nascono dall'averle tutte e
due. È ragionevole che sia così: guadagnare molto conta poco se non hai mai
dimostrato di saper pagare, e aver sempre pagato conta poco se guadagni
pochissimo. Le due cose si rinforzano a vicenda, e un guadagno che nasce in
questo modo si chiama **interazione**. Quando c'è di mezzo un'interazione, la
domanda «quanto vale ciascuna colonna?» non ha più una risposta ovvia.

L'idea di Shapley è far entrare in campo le colonne una alla volta, in tutti
gli ordini possibili, annotare per ciascuna quanto aggiunge nel momento in cui
entra, e infine fare la media. La media serve perché nessun ordine è quello
vero: in realtà le colonne non entrano una dopo l'altra, ma ci sono tutte
insieme. Non c'è ragione di preferire un ordine agli altri, e tenerli tutti è
l'idea di equità di Shapley.

Con due colonne gli ordini possibili sono due. Se entra prima il reddito,
porta il punteggio da 10 a 30 e aggiunge 20; poi entrano i pagamenti, che lo
portano da 30 a 50 e aggiungono 20. Se invece entrano prima i pagamenti,
portano il punteggio da 10 a 20 e aggiungono 10; poi entra il reddito, che lo
porta da 20 a 50 e aggiunge 30. Il merito del reddito è la media di quanto
aggiunge nei due ordini, $(20 + 30)/2 = 25$; quello dei pagamenti è
$(20 + 10)/2 = 15$. La somma dei meriti, $25 + 15 = 40$, è esattamente la
distanza fra il punteggio finale (50) e la risposta base (10): il guadagno è
stato ripartito per intero, senza avanzi e senza aggiunte.

Dove finiscono, allora, i dieci punti dell'interazione? Se li prende tutti la
colonna che entra per seconda: nel primo ordine sono i pagamenti, che da soli
valevano 10 e lì aggiungono 20; nel secondo è il reddito, che da solo valeva 20
e lì aggiunge 30. Ciascuna delle due colonne entra per seconda in metà degli
ordini, e quindi riceve quei dieci punti una volta su due, cioè cinque in
media. Infatti il reddito prende 25, i suoi 20 più cinque, e i pagamenti 15, i
loro 10 più cinque.

Per l'intero calcolo sono bastati quattro punteggi del modello, uno per ogni
gruppo di colonne che il modello può conoscere: nessuna, solo il reddito, solo
i pagamenti, tutte e due. Ogni colonna in più raddoppia i gruppi da provare,
perché ogni gruppo di prima va provato con la colonna nuova e senza.

Rimane da chiarire che cosa voglia dire che il modello «conosce solo il
reddito». Il modello vuole tutte le sue caselle piene, e la casella dei
pagamenti non si può lasciare vuota: bisogna metterci qualcosa al posto del
valore vero. Si possono prendere i pagamenti di molti altri clienti scelti a
caso e fare la media delle risposte; si possono prendere soltanto fra i
clienti che guadagnano quanto il nostro; oppure si può mettere un valore
fisso, come la media della colonna su tutti i clienti o uno zero, che per
convenzione vuol dire «niente». Il primo modo dice su che cosa si appoggia il
modello; il secondo dice che cosa raccontano i dati, perché tiene conto di come
reddito e pagamenti vanno insieme nei clienti veri.

La scelta sposta i numeri. Se si mette un valore fisso, cambia la risposta del
modello quando non sa niente; e poiché tutti i meriti sono la ripartizione
della distanza *da quella risposta*, cambiano anche loro. Fra i primi due modi,
invece, quella risposta resta la stessa, cioè la media delle risposte su tutti
i clienti: a cambiare sono i punteggi intermedi, quelli che il modello dà
quando conosce soltanto una parte delle colonne, e con essi il modo in cui la
distanza si divide.

Il modo di dividere rispetta quattro richieste di buon senso, ciascuna con il
suo nome. L’**efficienza** chiede che la somma dei meriti torni senza avanzi,
come qui, dove $25 + 15 = 50 - 10$. La **simmetria** chiede che due colonne
che svolgono lo stesso ruolo ricevano lo stesso merito. Nel calcolo completo
reddito e pagamenti non svolgono lo stesso ruolo, perché da soli valgono 20 e
10, e infatti prendono 25 e 15. Lo svolgono invece dentro l'interazione, cioè
nei dieci punti in più che nascono solo se ci sono tutti e due, e per questo
quei dieci punti si sono divisi a metà. Il **giocatore nullo** è la richiesta
che una colonna che non aggiunge mai niente, in nessun ordine, prenda zero.

Resta l’**additività**, la meno intuitiva delle quattro e la più utile. Se il
punteggio del cliente fosse la somma di due punteggi calcolati a parte, il
merito di una colonna sul totale sarebbe la somma dei meriti che la colonna
riceve su ciascuno dei due. Così un calcolo complicato, se è una somma, si può
spezzare nei suoi addendi: si calcolano i meriti su ciascuno e si sommano i
risultati. È così che si trattano i modelli in cui la risposta è la somma, o la
media, delle risposte di centinaia di alberi.

Sono richieste che sembrano ragionevoli a chiunque, anche se c'è chi contesta
che siano quelle giuste per spiegare un modello. La formula del 1953 si usa
ancora perché [c'è un solo modo di dividere il merito che le soddisfa tutte e
quattro insieme]{.pt-matita}. Il modo è unico, però, soltanto dopo che si è
deciso che cosa risponde il modello quando non gli si fa sapere una colonna:
questa decisione spetta a chi fa il calcolo, e nessuna delle quattro richieste
dice quale sia quella giusta.

`````

`````{tab} Superiore

Sia $N = \{1, \dots, n\}$ l'insieme delle feature e sia $v(S)$ il valore della
coalizione $S \subseteq N$, cioè la predizione attesa quando si conoscono solo
le feature in $S$ e si marginalizza sulle altre. In particolare
$v(\varnothing) =
\mathbb{E}[f(\mathbf{x})]$ è la risposta base e $v(N) = f(\mathbf{x}_0)$. Il
valore di Shapley della feature $i$ è la media dei suoi **contributi
marginali** (*marginal contributions*) su tutti gli ordini di ingresso:

$$
\phi_i = \sum_{S \subseteq N \setminus \{i\}}
   \frac{|S|!\,\big(n - |S| - 1\big)!}{n!}\,
   \big[\, v(S \cup \{i\}) - v(S) \,\big],
$$

dove $v(S \cup \{i\}) - v(S)$ è quanto aggiunge $i$ unendosi alla coalizione
$S$, e il coefficiente combinatorio è la frazione delle permutazioni in cui le
feature che precedono $i$ sono esattamente quelle di $S$. [Questa è l’unica
attribuzione che soddisfa quattro assiomi]{.pt-matita}:

- **Efficienza**: $\sum_{i} \phi_i = v(N) - v(\varnothing) =
  f(\mathbf{x}_0) - \mathbb{E}[f(\mathbf{x})]$.
  La somma dei contributi è esattamente lo scarto della predizione dalla
  risposta base, senza residui né eccedenze.
- **Simmetria**: se due feature danno lo stesso contributo a ogni coalizione
  ($v(S \cup \{i\}) = v(S \cup \{j\})$ per ogni $S$ che non contiene né $i$
  né $j$), allora $\phi_i = \phi_j$.
- **Giocatore nullo** (*null player*): una feature che non cambia mai il valore
  ($v(S \cup \{i\}) = v(S)$ per ogni $S$) riceve $\phi_i = 0$, e la si può
  togliere dal gioco senza alterare i valori delle altre, perché per ogni altra
  feature il contributo a una coalizione che contiene $i$ è lo stesso che
  senza.
- **Additività**: i valori di Shapley di una somma di modelli sono la somma
  dei valori dei singoli modelli; è la proprietà che rende trattabili gli
  ensemble.

Che questi siano gli assiomi giusti per spiegare un modello è oggetto di
dibattito. Kumar e colleghi mostrano che i valori di Shapley, usati come
misura d'importanza, pongono problemi matematici i cui rimedi aggiungono
complessità (ad esempio il ragionamento causale), e che non rispondono in modo
naturale alle domande che una persona rivolge a una spiegazione
{cite}`kumar2020problems`.

Neppure la funzione $v$ è data: va scelta, e la scelta conta. Le feature fuori
da $S$ si possono marginalizzare sulla loro distribuzione (variante
*interventista*), condizionare a quelle presenti (variante *condizionale*)
oppure fissare a un riferimento $r$ (variante *baseline*, in cui
$v(\varnothing) = f(r)$). Le tre scelte producono attribuzioni diverse per lo
stesso modello e lo stesso punto {cite}`sundararajan2020many`. Il teorema di
unicità riguarda il modo di ripartire una volta dato il gioco, mentre cambiare
$v$ significa cambiare gioco, e nessun assioma dice quale dei tre sia quello da
giocare. Il disaccordo fra le tre varianti sta quindi a monte della formula,
nella scelta della funzione valore, che ripropone la domanda se si voglia
spiegare il modello o il mondo, già incontrata in {doc}`Aprire la scatola
nera </Interpretabilita/overview>`.

La variante interventista risponde alla domanda «su che cosa si appoggia
*questo modello*?», quella condizionale alla domanda «che cosa dice *il
dato*?»: sono due domande diverse, ed è giusto rispondere con due numeri
diversi. Janzing, Minorics e Blöbaum leggono la variante interventista in
termini causali: togliere una feature è un intervento sull'ingresso del
modello nel senso di Pearl, e per questo la ritengono la nozione corretta
quando la domanda riguarda il modello {cite}`janzing2020feature`. La causalità
di cui parlano, però, sta dentro il modello: nessuna delle due varianti
stabilisce relazioni di causa ed effetto fra le grandezze del mondo reale.

Nell'esempio dei due giocatori, con $v(\varnothing)=10$, $v(\{1\})=30$,
$v(\{2\})=20$ e $v(\{1,2\})=50$, la formula dà $\phi_1 = 25$ e $\phi_2 = 15$,
in accordo con la media sugli ordini, e l'uguaglianza $\phi_1 + \phi_2 = 40 =
v(N) - v(\varnothing)$ verifica l'efficienza. Il calcolo esatto, però, va
incontro a un'esplosione combinatoria. La somma relativa a una singola feature
si estende a $2^{\,n-1}$ coalizioni (i sottoinsiemi che non contengono $i$), e
le coalizioni distinte sono in tutto $2^n$, cioè più di un miliardo per
$n = 30$. Con entrambi i conteggi il calcolo diventa
impraticabile oltre poche decine di feature. SHAP aggira questo problema
stimando la somma per campionamento (KernelSHAP) oppure, sugli alberi,
sfruttandone la struttura (TreeSHAP).

`````

## SHAP: i valori di Shapley, resi praticabili

Per calcolare i valori di Shapley esatti bisogna provare tutte le
**coalizioni**, cioè tutti i gruppi di feature che si possono formare. Poiché
ogni colonna può esserci o non esserci, con $n$ colonne i gruppi sono $2^n$, e
con trenta colonne superano il miliardo. L'idea di usare i valori di Shapley
per spiegare la singola predizione, stimandoli su un campione di ordini
estratti a caso invece che su tutti, si deve a Erik Štrumbelj e Igor
Kononenko, che la proposero nel 2010 {cite}`strumbelj2010efficient` e la
estesero nel 2014 {cite}`strumbelj2014explaining`.

Nel 2017 Scott Lundberg e Su-In Lee {cite}`lundberg2017unified` hanno riunito
sei metodi esistenti, fra cui LIME e DeepLIFT, in una sola famiglia: quella dei
metodi che spiegano una risposta come somma di contributi delle feature. Hanno
poi mostrato che in questa famiglia una sola soluzione rispetta le proprietà
richieste, cioè i valori di Shapley, che chiamano valori **SHAP** (*SHapley
Additive exPlanations*), e come stimarla in modo efficiente. LIME ha la stessa
forma, e a distinguerlo da SHAP è il peso dato a ciascuno dei casi generati:
LIME lo fissa a occhio, in base alla somiglianza con il caso da spiegare, SHAP
lo ricava dalla formula di Shapley. Da allora SHAP è diventato uno degli
strumenti più usati per spiegare una decisione dall'esterno, a modello già
addestrato.

`````{tab} Elementare

SHAP non cambia la definizione, e restituisce ancora i contributi «equi» di
Shapley: cambia il modo in cui li ottiene, con due scorciatoie diverse a
seconda del modello.

Se il modello è una scatola chiusa qualunque, si usa **KernelSHAP**, che prova
solo alcuni gruppi di colonne, scelti a caso, e da quelli ricostruisce i
meriti di tutte. La ricostruzione si fa di nuovo con una somma pesata, come
in LIME, ma i pesi non sono scelti a occhio: li dà la formula di
Shapley, e questo garantisce che il risultato tenda ai numeri giusti.

Se invece il modello è fatto di alberi di decisione, le catene di domande
sì/no della sezione sui modelli trasparenti, si usa **TreeSHAP**, che sfrutta
la forma dell'albero per calcolare i meriti esatti senza provare niente a
caso. I meriti sono esatti, s'intende, rispetto al modo che si è scelto per
«spegnere» una colonna, che resta una scelta anche qui.

C'è un caso in cui l'effetto di questa scelta si vede con chiarezza. Nella
pratica di Maria due caselle dicono quasi la stessa cosa, lo stipendio al mese
e quello all'anno, e il modello ne guarda una sola. Spegnendo una delle due e
non l'altra si finisce per chiedere al modello che cosa direbbe di chi guadagna
mille euro al mese e centomila all'anno, cioè di un cliente che non esiste. Il
risultato è che [il merito va tutto alla casella che il modello guarda, e zero
all'altra]{.pt-matita}, anche se per Maria l'altra diceva la stessa identica
cosa.

Rispetto ad altri metodi, i valori di Shapley danno una garanzia in più, che
si vede confrontando due versioni dello stesso modello. Se nella seconda
versione il reddito aggiunge più punti che nella prima in ogni gruppo in cui
entra (da solo, con i pagamenti, con qualunque altra colonna), il merito del
reddito nella seconda non può essere più basso che nella prima. Sembra ovvio,
eppure l'importanza da impurità degli alberi non dà questa garanzia.

Il risultato si legge nel grafico a cascata della {numref}`fig-shap-contributi`.
Si parte dalla risposta base e si impilano i contributi, uno per riga: quelli
che alzano la risposta vanno verso destra, in terracotta (il rosso mattone);
quelli che la abbassano tornano verso sinistra, in teal (il verde-azzurro
scuro). Alla fine si arriva alla risposta per *questo* cliente, spiegata voce
per voce.

`````

`````{tab} Superiore

KernelSHAP riformula il calcolo come una regressione lineare pesata sulle
coalizioni. Se si campionano sottoinsiemi $S$ e li si pesa con il **kernel di
Shapley** $\pi(S) = \frac{n-1}{\binom{n}{|S|}\,|S|\,(n - |S|)}$, la soluzione
ai minimi quadrati converge ai valori di Shapley. È questa scelta dei pesi a
distinguere SHAP da LIME, i cui pesi euristici non hanno la stessa garanzia.

Anche con i pesi giusti, però, resta da calcolare la funzione valore, e qui la
garanzia si indebolisce. KernelSHAP approssima $v(S) =
\mathbb{E}\big[f(\mathbf{x}) \mid \mathbf{x}_S\big]$ con l'attesa marginale,
cioè sostituisce le feature assenti con valori estratti da un insieme di
riferimento. Questo equivale all'ipotesi di indipendenza fra le feature, che
Lundberg e Lee dichiarano nel passaggio in cui derivano l'approssimazione
{cite}`lundberg2017unified`. Quando le feature sono correlate le due quantità
divergono {cite}`aas2021explaining`, e la divergenza non è piccola: se due
colonne sono quasi identiche e il modello ne usa una sola, [la versione
marginale dà tutto il merito alla colonna usata e zero all'altra]{.pt-matita},
mentre quella condizionale lo ripartisce fra le due.

Qui si ripresenta la domanda se si voglia spiegare il modello o il mondo, e da
essa nasce l'equivoco più comune: KernelSHAP spiega sistematicamente il modello,
mentre chi legge il risultato crede spesso che spieghi il mondo.

TreeSHAP, introdotto in un lavoro successivo di Lundberg, Lee e altri
{cite}`lundberg2020local`, elimina invece il campionamento per i modelli ad
albero: propaga lungo l'albero le popolazioni delle coalizioni, con costo
$O(T L D^2)$, dove $T$ è il numero di alberi, $L$ quello delle foglie e $D$
la profondità. I valori sono esatti rispetto alla $v$ che l'implementazione
adotta. La variante *path-dependent* stima $v$ dalle popolazioni dei nodi
dell'albero, e quindi non riproduce la marginalizzazione pura; la variante
*interventional* calcola invece la marginalizzazione, rispetto a un insieme di
riferimento esplicito.

Il vantaggio teorico dei valori di Shapley, e quindi di ogni loro calcolo
esatto, è la **consistenza**: se si modifica il modello in modo che una
feature contribuisca di più in ogni coalizione, il suo valore SHAP non può
diminuire. L'importanza da impurità della sezione sui modelli trasparenti
*non* garantisce questa monotonia.

Oltre al grafico a cascata (*waterfall*), che riguarda una sola predizione, si
usano il *force plot*, che dispone gli stessi contributi come forze
contrapposte lungo una retta, e soprattutto il **beeswarm**. Il beeswarm
impila i valori SHAP di migliaia di istanze, una riga per feature, e
ricostruisce così una vista globale (quali feature contano e in quale
direzione) a partire da molte spiegazioni locali. È questo passaggio dal
locale al globale a rendere SHAP così usato.

`````

```{figure} ../figures/shap-contributi.svg
:name: fig-shap-contributi
:alt: "Grafico a cascata di una singola risposta del modello. A sinistra una linea verticale tratteggiata al valore base E[f(x)] uguale a 0,20. Quattro barre orizzontali si impilano dal basso verso l'alto: 'storia = buona’ aggiunge +0,18 verso destra in terracotta, 'reddito = alto’ aggiunge +0,10, 'eta = 40' aggiunge +0,04, mentre in cima 'debito = alto’ sottrae 0,08 tornando verso sinistra in teal. Si arriva all'output f(x) uguale a 0,44, segnato da una seconda linea verticale tratteggiata più a destra della prima."
:width: 85%

Un grafico a cascata (*waterfall*) SHAP scompone una singola risposta. Qui il
modello risponde con una probabilità, cioè con un numero fra $0$ e $1$, e non
con un punteggio da 0 a 100 come nell'esempio del prestito con i punteggi 10,
30, 20 e 50: cambia la scala, ma il ragionamento resta lo stesso. Si parte
dalla riga tratteggiata di sinistra, la risposta base, cioè quanto risponde il
modello quando di questo cliente non sa niente: $0{,}20$. Nel disegno la
risposta base è scritta $\mathbb{E}[f(x)]$, la notazione matematica per «la
media delle risposte del modello su tutti i clienti». È una delle scelte
possibili, la più comune: al posto di «niente» si mette la media di tutti,
invece di uno zero o dei valori di un cliente preso a caso. Se si cambia questa
scelta si sposta la riga tratteggiata di sinistra e, con essa, tutte le barre.
Dalla risposta base si impilano poi i contributi, uno per riga, partendo dal
basso: le barre che vanno verso destra, in terracotta, alzano la risposta;
quella che torna verso sinistra, in teal, la abbassa. La seconda riga
tratteggiata è la risposta per questo cliente, $0{,}44$, e la risposta base più
la somma dei contributi la raggiunge esattamente ($0{,}20 + 0{,}18 + 0{,}10 +
0{,}04 - 0{,}08 = 0{,}44$): è la proprietà chiamata efficienza.
```

## Controfattuali: cosa sarebbe dovuto cambiare

LIME e SHAP rispondono alla domanda «perché questa decisione?». A chi si è
visto negare un prestito, però, interessa spesso un'altra domanda, più
pratica: «che cosa devo cambiare perché la prossima volta sia un sì?». È
la domanda a cui risponde la spiegazione **controfattuale** (*counterfactual
explanation*), formalizzata nel 2017 da Sandra Wachter, Brent Mittelstadt e
Chris Russell {cite}`wachter2017counterfactual` come risposta al dibattito sul
«diritto alla spiegazione» nel GDPR, di cui si è detto in
{doc}`Aprire la scatola nera </Interpretabilita/overview>`.

Gli autori sostenevano che il GDPR non dà un diritto vincolante a farsi
spiegare il funzionamento del modello, e proponevano il controfattuale come la
spiegazione che serve comunque all'interessato: gli permette di capire la
decisione, di contestarla e di sapere che cosa cambiare, senza aprire il
modello. Nel 2025 la Corte di giustizia, con la sentenza C-203/22, ha
riconosciuto invece all'interessato il diritto a una spiegazione della
procedura e dei principi applicati ai suoi dati, e ha indicato che può essere
appropriato dirgli in che misura una variazione dei suoi dati avrebbe portato a
un risultato diverso.

`````{tab} Elementare

Un controfattuale è un'affermazione di questo tipo: «se il tuo reddito fosse
stato 30 000 € invece di 24 000, il prestito sarebbe stato approvato». Non ti
dice come funziona il modello al suo interno: [ti dice la modifica più piccola
che avrebbe ribaltato la decisione]{.pt-matita}. Per questo si dice che è
**azionabile** (*actionable*): indica una via d'uscita concreta, e non una
diagnosi astratta.

Perché un controfattuale sia buono servono due qualità. Primo, deve essere
vicino alla tua situazione reale: «guadagna 200 000 € in più» ribalta sì la
decisione, ma non serve a nessuno, mentre «riduci di una rata i tuoi debiti» è
molto più utile. Secondo, deve essere plausibile e realizzabile: suggerire di
cambiare l'età non ha senso, perché l'età non è una leva su cui puoi agire.

Quanto sia «minimo» un cambiamento, però, va misurato voce per voce: ad
esempio, mille euro sul reddito di un anno sono un'inezia, mentre mille euro
sulla rata del mese sono moltissimi. Conta anche il numero di caselle da
toccare: una sola si riesce a cambiare, dodici insieme no.

La stessa ricerca serve anche a chi ha l'intenzione opposta: trovare il
ritocco più piccolo che ribalta la risposta di un modello è ciò che fa
chi vuole imbrogliarlo. La differenza sta nell'uso che se ne fa: chi imbroglia
il modello nasconde quel ritocco, mentre il controfattuale lo scrive nero su
bianco e te lo consegna.

`````

`````{tab} Superiore

[Wachter e colleghi cercano un punto $\mathbf{x}_{\mathrm{cf}}$ che ottenga
l'esito desiderato $y'$ restando il più vicino possibile all'istanza originale
$\mathbf{x}_0$]{.pt-matita}, minimizzando

$$
\operatorname*{arg\,min}_{\mathbf{x}_{\mathrm{cf}}}\;
   \lambda\,\big(f(\mathbf{x}_{\mathrm{cf}}) - y'\big)^2
   + d(\mathbf{x}_{\mathrm{cf}}, \mathbf{x}_0),
$$

dove il primo termine spinge la predizione verso il valore bersaglio $y'$ (la
soglia di approvazione) e $d$ misura quanto $\mathbf{x}_{\mathrm{cf}}$ si
discosta da $\mathbf{x}_0$. Nel paper la distanza è di Manhattan ($L_1$), con
ogni feature divisa per la propria deviazione assoluta mediana (MAD): questa
scelta favorisce le modifiche sparse e rende confrontabili scale diverse. Il
moltiplicatore $\lambda$ non va regolato a mano come un compromesso: lo si fa
crescere finché la predizione non rientra in una tolleranza fissata attorno a
$y'$, così che il primo termine agisca da vincolo e, sotto quel vincolo, si
minimizzi la distanza. Estensioni successive aggiungono vincoli di
plausibilità (restare sul supporto dei dati) e di azionabilità (non modificare
feature immutabili come l'età o l'etnia).

Il problema ha poi un parallelo tecnico esatto: cercare la perturbazione minima
di $\mathbf{x}_0$ che cambia l'uscita del modello è, formalmente, lo stesso
problema degli esempi avversari, cioè degli input modificati in modo
impercettibile che ingannano una rete. Li hanno scoperti Szegedy e colleghi
{cite}`szegedy2014intriguing` e li hanno spiegati Goodfellow, Shlens e Szegedy
{cite}`goodfellow2015explaining`; il {doc}`capitolo sull'AI
responsabile </AIResponsabile/privacy-e-robustezza>` li tratta nella sezione
che porta il loro nome. La matematica è la stessa, ma l'intento è opposto: un
esempio avversario nasconde la perturbazione per ingannare il modello, mentre
un controfattuale la mostra per spiegarlo e per offrire una via d'azione.

`````

### Uno o molti: la diversità dei controfattuali

Un controfattuale singolo indica una strada sola, e non è detto che chi lo
riceve possa percorrerla. Mothilal, Sharma e Tan
{cite}`mothilal2020explaining` propongono di restituirne un piccolo insieme,
scelto in modo che sia valido, vicino alla situazione reale e **vario**, con
un metodo noto come DiCE (*Diverse Counterfactual Explanations*; con lo stesso
nome esiste anche la libreria che lo implementa). La varietà delle risposte si
misura con un solo numero, che vale zero quando due di esse coincidono e
cresce man mano che si allontanano fra loro: il determinante di una tabella
delle loro somiglianze.

`````{tab} Elementare

Per Maria, la ricerca del controfattuale più vicino indica una sola strada:
guadagnare seimila euro in più all’anno. Sulla carta è la strada meno costosa,
ma per lei può essere impraticabile, se per contratto lo stipendio resterà
fermo per un anno. Le sarebbe servito sapere che c’erano anche altre strade:
ridurre di trecento euro al mese le rate dei debiti, oppure restare altri sei
anni nell’impiego attuale, arrivando a otto anni di anzianità invece di due.

La ricerca trova una sola strada, e sempre sulla stessa voce, per il modo in
cui misura il costo. Lo spostamento di ogni voce si misura rispetto a quanto
quella voce varia di solito fra le persone, e con questa misura ogni passo
verso il sì ha un costo diverso a seconda della voce: in questo modello, per
Maria come per chiunque altro, il reddito è la voce su cui il sì costa meno.

Combinare più voci non aiuta, perché ogni tratto di strada percorso con la
rata costa più dello stesso tratto percorso con il reddito: conviene fare
tutta la strada con il reddito. Per questo, chiedendo tre risposte senza
chiedere che siano diverse, si otterrebbero tre versioni della stessa:
seimila euro in più, o qualche centinaio di euro oltre.

[Per avere tre strade diverse bisogna premiare la differenza]{.pt-matita}. Si
dà un voto all'insieme delle risposte, che premia sia la loro vicinanza alla
situazione reale sia la loro distanza reciproca. Tre risposte quasi uguali
prendono un voto di varietà quasi nullo, tre leve diverse un voto alto; nel
punteggio complessivo, così, le tre leve battono le tre varianti del reddito:
in media sono un po’ più lontane dalla situazione reale, ma sono molto più
varie.

La varietà, però, si ottiene a scapito della vicinanza, e non basta che le
risposte siano diverse: devono anche restare possibili. Le voci che non si
possono cambiare, come l’età, si escludono dalla ricerca fin dall'inizio. Gli
anni di lavoro non si possono aumentare a piacere: bisogna aspettarli. Certe
voci, poi, cambiano insieme: sei anni di lavoro in più portano con sé anche
sei anni d’età in più, e un voto che guarda le voci una per una non lo sa.
Infine, ogni strada vale soltanto per il modello che l'ha indicata: un altro
modello accurato quasi quanto questo, o lo stesso modello riaddestrato l'anno
dopo, potrebbe chiedere a Maria un'altra cosa.

`````

`````{tab} Superiore

Dati il modello $f$, l’istanza $\mathbf{x}_0$ e l’esito desiderato, DiCE cerca
$k$ controfattuali insieme minimizzando

$$
\frac1k\sum_{i=1}^{k} \ell\big(f(\mathbf{c}_i)\big)
+ \frac{\lambda_1}{k}\sum_{i=1}^{k} d(\mathbf{c}_i, \mathbf{x}_0)
- \lambda_2 \det\mathbf{K},
\qquad
K_{ij} = \frac{1}{1 + d(\mathbf{c}_i, \mathbf{c}_j)},
$$

dove $\ell$ è una perdita a cerniera (*hinge loss*) sul logit,
$\max\big(0,\, 1 - z\cdot
\mathrm{logit}\,f(\mathbf{c})\big)$ con $z = \pm 1$ secondo la classe voluta,
che si annulla solo quando il controfattuale sta dalla parte giusta con un
margine. La distanza $d$ è quella $L_1$ pesata di Wachter. Il determinante del
nucleo di un processo puntuale determinantale, infine, misura la diversità:
$\det
\mathbf{K}$ tende a $1$ quando i controfattuali si allontanano fra loro
($\mathbf{K} \to \mathbf{I}$), e si annulla quando due coincidono, perché la
matrice ha allora due righe uguali. Il paper sceglie $\lambda_1 = 0{,}5$ e
$\lambda_2 = 1$ con una ricerca su griglia: sono pesi fissi, a differenza del
$\lambda$ di Wachter, che cresce fino a imporre il vincolo. Il metodo accetta
anche vincoli di intervallo e l’elenco delle feature modificabili e, per
ottenere controfattuali sparsi, esegue una passata finale che ripristina, una
alla volta e finché la classe non cambia, le feature il cui scarto sta sotto
una soglia.

Già con un modello lineare si vede che il singolo controfattuale di Wachter
non basta. Con la distanza $L_1$ pesata il problema è un programma lineare, il
cui minimo sta su un vertice: si muove quindi la sola feature che sposta il
logit al costo più basso, cioè quella con $|w_j|\,\mathrm{MAD}_j$ massimo.
Questo vale con feature continue, senza vincoli di intervallo attivi e senza
pareggi fra i $|w_j|\,\mathrm{MAD}_j$. [La risposta muove sempre la stessa
feature, e $k$ risposte senza il termine di diversità ne sono $k$
varianti]{.pt-matita}.

Il determinante, però, non coglie un aspetto che resta aperto: due
controfattuali diversi possono essere entrambi irrealizzabili, e la diversità
misurata sulle feature non dice niente sulle dipendenze fra le feature stesse.

Il controfattuale, infine, vale per il modello che lo ha prodotto. Modelli
quasi equivalenti sui dati (è l'effetto Rashomon) possono trattare
diversamente la stessa persona, e un controfattuale valido per uno può non
esserlo per un altro, o per lo stesso modello riaddestrato. Pawelczyk,
Broelemann e Kasneci danno un limite superiore al costo dei controfattuali in
presenza di questa molteplicità, e trovano che i controfattuali vicini ai dati
reali sono più robusti di quelli più sparsi, anche se sul singolo modello
hanno un costo maggiore {cite}`pawelczyk2020counterfactual`.

`````

Il calcolo sui controfattuali di Maria, la cliente a cui il modello ha negato
il prestito, usa un modello lineare, cioè un punteggio dato dalla somma pesata
di tre voci: reddito, rata dei debiti e anni nell’impiego attuale. Il modello
mette Maria a un passo dal sì: il suo punteggio vale $-1$, e il prestito si
concede da $0$ in su. Il punteggio è il logit, e un
logit zero corrisponde a una probabilità del 50%. Per ogni voce il programma
trova lo spostamento che porta il punteggio a zero e ne calcola il costo; poi
confronta, con l’obiettivo di DiCE, l’insieme delle tre leve con tre varianti
della leva meno costosa.

```python
import numpy as np

# un modello lineare per il prestito: reddito (migliaia di euro l'anno),
# rata dei debiti (centinaia di euro al mese), anni nell'impiego attuale
nomi = ["reddito", "rata", "anni di lavoro"]
w = np.array([1 / 6, -1 / 3, 1 / 6])
x0 = np.array([24.0, 6.0, 2.0])
b = -1.0 - w @ x0                        # Maria sta a logit -1: negato
mad = np.array([8.0, 3.0, 4.0])          # deviazione assoluta mediana di ogni voce


def costo(c, x):
    """Distanza L1 pesata con la MAD, quella di Wachter e colleghi."""
    return np.sum(np.abs(c - x) / mad)


# con un modello lineare il controfattuale più vicino muove una voce sola:
# per ciascuna, quanto va spostata perché il logit arrivi a zero
leve = []
for j in range(3):
    c = x0.copy()
    c[j] += -(w @ x0 + b) / w[j]
    leve.append(c)
    print(f"solo {nomi[j]:15s} -> {c[j]:5.1f}   costo {costo(c, x0):.2f}")
piu_vicino = int(np.argmin([costo(c, x0) for c in leve]))
print("il controfattuale più vicino muove:", nomi[piu_vicino])


def diversita(insieme):
    """Il determinante di K, con K_ij = 1 / (1 + distanza fra c_i e c_j)."""
    K = np.array([[1 / (1 + costo(ci, cj)) for cj in insieme] for ci in insieme])
    return np.linalg.det(K)


def perdita(insieme, l1=0.5, l2=1.0):
    """L'obiettivo di DiCE: cerniera sul logit, distanza media, meno la diversità."""
    cerniera = np.mean([max(0.0, 1 - (w @ c + b)) for c in insieme])
    distanza = np.mean([costo(c, x0) for c in insieme])
    return cerniera + l1 * distanza - l2 * diversita(insieme)


varianti = [x0 + [d, 0, 0] for d in (6.0, 6.5, 7.0)]   # tre volte la stessa leva
for nome, insieme in [("tre leve diverse", leve), ("tre volte il reddito", varianti)]:
    print(f"{nome:21s} distanza media {np.mean([costo(c, x0) for c in insieme]):.4f}, "
          f"diversità {diversita(insieme):.4f}, perdita {perdita(insieme):.4f}")
```

```text
solo reddito         ->  30.0   costo 0.75
solo rata            ->   3.0   costo 1.00
solo anni di lavoro  ->   8.0   costo 1.50
il controfattuale più vicino muove: reddito
tre leve diverse      distanza media 1.0833, diversità 0.7554, perdita 0.7863
tre volte il reddito  distanza media 0.8125, diversità 0.0130, perdita 1.3099
```

La leva meno costosa è il reddito, che passa da $24$ a $30$ migliaia di euro,
e da sola costituisce l'intero controfattuale più vicino. Le tre varianti del
reddito sono in media più vicine a Maria, $0{,}8125$ contro $1{,}0833$, ma la
loro diversità è quasi nulla, $0{,}0130$ contro $0{,}7554$, e per questo
l’obiettivo, che va minimizzato, le scarta: vale $1{,}3099$ contro $0{,}7863$.

Il primo termine dell'obiettivo, la perdita a cerniera, penalizza le risposte
che non hanno superato il confine con un margine, e qui non si annulla per
nessuna: si azzera solo quando il punteggio supera $1$, mentre le leve si
fermano esattamente a zero, dove la perdita vale $1$. Due delle tre varianti
del reddito vanno un poco oltre, e ricevono una penalità minore.

## Regole invece di pesi: gli anchor

LIME e SHAP restituiscono un elenco di colonne con un numero accanto a
ciascuna, e per coglierne il senso bisogna saper interpretare quei numeri.
Esiste una forma di spiegazione locale che non richiede questo sforzo: la
regola.

`````{tab} Elementare

Una regola di questo tipo si legge così:

> «Finché il reddito supera i 30 000 € e negli ultimi due anni non ci sono
> state rate non pagate, questo modello dice quasi sempre sì, qualunque cosa
facciano le
> altre colonne.»

Una regola come questa si chiama **anchor**, in italiano àncora, e cambia il
tipo di risposta. LIME dice quanto ogni colonna ha pesato *in questo caso*,
mentre [un anchor dice quali condizioni bastano perché la risposta resti quasi
sempre la stessa, e questa è una promessa verificabile]{.pt-matita}: si prende
la regola, si cercano altri casi che la soddisfano e si controlla se il modello
risponde sempre allo stesso modo.

Da questa verifica nascono le due misure che accompagnano ogni anchor. La
**precisione** (*precision*) dice quanto spesso la regola indovina la risposta
del modello: se su cento clienti che soddisfano la regola il modello dice sì a
novantasette, la precisione è del 97%. La **copertura** (*coverage*) dice a
quanti clienti la regola si applica: se su diecimila clienti duemila hanno un
reddito sopra i 30 000 € e nessuna rata non pagata, la copertura è del 20%.

Le due misure variano di solito in senso opposto: più condizioni si aggiungono,
meno persone soddisfano la regola, e di norma la regola diventa più precisa.
Una regola con dieci condizioni è quasi sempre esatta, ma vale per quasi
nessuno; una regola con una condizione sola vale per molti, ma sbaglia spesso.
In pratica un buon anchor vale per il maggior numero possibile di persone senza
scendere sotto la precisione richiesta, e di solito è anche il più corto.

Su una fotografia il problema si complica: prima ancora di scrivere una regola
bisogna decidere che cosa sia una condizione, cioè tornare a dividere
l'immagine in pezzi, come fa LIME.

I dati non dicono quanto alta debba essere la precisione richiesta: lo decide
chi usa lo strumento, che di solito la fissa molto in alto, ad esempio al 95%.
La precisione, poi, non si conosce in modo esatto, ma si stima provando la
regola su un campione di casi, e per questo si chiede che superi il 95% con
buona sicurezza. Una precisione alta assicura che la regola descriva bene il
modello, non che il modello abbia ragione: un anchor precisissimo su un
modello sbagliato descrive perfettamente un errore.

`````

`````{tab} Superiore

Gli anchor {cite}`ribeiro2018anchors` sono degli stessi autori di LIME, e
nascono per rimediare a un difetto dichiarato di quel metodo: un modello
lineare locale non dice dove finisce la sua validità, e chi lo legge non ha
modo di sapere se l'approssimazione vale un pixel più in là o su mezzo
dataset.

Un anchor è un predicato $A$ sull'istanza (una congiunzione di condizioni
sulle feature) tale che, campionando perturbazioni $\mathbf{z}$ da una
distribuzione $\mathcal{P}$ condizionata al fatto che $A$ resti soddisfatto, il
modello mantenga la stessa predizione con alta probabilità:

$$
\operatorname{prec}(A) = \mathbb{E}_{\mathbf{z} \sim \mathcal{P}(\cdot \mid A)}
\big[\, \mathbb{1}[\,f(\mathbf{z}) = f(\mathbf{x}_0)\,] \,\big] \;\ge\; \tau ,
$$

tipicamente con $\tau = 0{,}95$, una soglia scelta da chi analizza e non
dedotta dai dati. Poiché per un modello qualsiasi $\operatorname{prec}(A)$ non
si calcola esattamente, il vincolo che si impone è probabilistico,
$P\big(\operatorname{prec}(A) \ge \tau\big) \ge 1 - \delta$, e la precisione si
stima per campionamento. Fra tutti i predicati che soddisfano il vincolo si
cerca quello di copertura massima, $\operatorname{cov}(A) =
\mathbb{E}_{\mathbf{z}\sim\mathcal{P}}[\mathbb{1}[A(\mathbf{z})]]$. La ricerca
procede aggiungendo una condizione alla volta e stimando ogni volta la
precisione per campionamento. Dato che ogni valutazione ha un costo, la scelta
del candidato da affinare è formulata come un problema di *best-arm
identification*, la variante dei {doc}`bandit a più
braccia </ReinforcementLearning/banditi>` in cui conta soltanto trovare il
braccio migliore, e l'algoritmo KL-LUCB fornisce gli intervalli di confidenza
sulla precisione.

Rispetto a LIME, il vantaggio è la fedeltà dichiarata: [un anchor non
approssima il modello ma ne delimita il comportamento, e la sua precisione è un
numero misurato invece che una speranza]{.pt-matita}. Il limite è che con
feature continue e in alta dimensione le regole diventano lunghe, oppure la
copertura crolla; inoltre su dati non tabellari, come immagini e testo, bisogna
prima definire che cosa sia una «condizione», e questo riporta tutti i
problemi di rappresentazione di LIME.

`````

## Quel che manca: i negativi pertinenti

I controfattuali chiedono che cosa cambiare. Accanto a questa domanda ce n'è
una gemella ma asimmetrica, che va distinta perché risponde a un dubbio diverso:
non «che cosa devo cambiare?», ma «che cosa, fra ciò che non c'è, sta
determinando la risposta?».

`````{tab} Elementare

Cambiamo per un momento il compito del modello. Ora il modello guarda una
cifra scritta a mano, come quelle sulle buste da lettera, e deve dire quale
cifra è; su una certa immagine risponde $3$. Su questa risposta si possono
fare due domande diverse.

La prima domanda è: quali tratti dell'immagine bastano perché resti un $3$?
Se si cancella tutto il resto e restano solo quei tratti, la risposta non
cambia. Questi tratti sono i **positivi pertinenti** (*pertinent positives*),
il minimo indispensabile che deve essere presente.

La seconda domanda è: quale tratto, se ci fosse, farebbe diventare l'immagine
un $8$? Un piccolo arco a sinistra, che chiuda le due pance. Quel tratto è un
**negativo pertinente** (*pertinent negative*): non c'è nell'immagine, e la sua
assenza è parte del motivo per cui la risposta è $3$ e non $8$. È la stessa
domanda del controfattuale («che cosa avrebbe cambiato la risposta?»), posta
però soltanto su ciò che si può aggiungere. Il tratto si cerca fra quelli che
una mano potrebbe scrivere: anche trenta pixel sparsi qua e là, se scelti
apposta, possono ribaltare la risposta, ma nessuno li riconoscerebbe come un
otto.

È la differenza fra dire «è un tre per via di questi tratti» e dire «è un tre
e non un otto perché manca questo». La seconda frase è il modo in cui le
persone spiegano le cose, e in medicina è la forma abituale del ragionamento.
Un medico che esclude l'influenza, ad esempio, non guarda solo ai sintomi che
il paziente ha, ma anche a quelli che non ha: febbre alta sì, ma nessun dolore
muscolare e nessuna tosse.

`````

`````{tab} Superiore

Il **Contrastive Explanation Method** (CEM) {cite}`dhurandhar2018explanations`
formalizza le due nozioni cercando, attorno all'istanza $\mathbf{x}_0$, due
perturbazioni minime di segno opposto.

Il positivo pertinente è la porzione minima di $\mathbf{x}_0$ che, da sola,
conserva la classificazione: si cerca $\boldsymbol{\delta}$ sparso tale che
$f(\boldsymbol{\delta})$ dia la stessa classe di $f(\mathbf{x}_0)$, con
$\boldsymbol{\delta}$ contenuto in $\mathbf{x}_0$.
Il negativo pertinente è la perturbazione minima additiva che cambia
la classe: si cerca $\boldsymbol{\delta}$ tale che
$f(\mathbf{x}_0 + \boldsymbol{\delta})$ dia una classe diversa, con
$\boldsymbol{\delta}$ di norma minima.

La formulazione usa una regolarizzazione elastica ($L_1$ più $L_2$) per
ottenere perturbazioni sparse e interpretabili e, facoltativamente, un termine
di penalità costruito con un autoencoder addestrato sui dati. Questo termine
spinge la soluzione a restare sulla varietà dei dati plausibili, invece di
finire in una zona dello spazio dove non si trova nessun esempio reale. È lo
stesso vincolo di plausibilità già incontrato per i controfattuali, imposto
qui in modo esplicito.

Le due nozioni sono strettamente imparentate con i controfattuali e con gli
anchor. Il negativo pertinente *è* un controfattuale, cercato però solo fra le
perturbazioni additive e presentato come «ciò che manca» invece che come «ciò
che cambierebbe». Il positivo pertinente è invece parente dell'anchor, ma
risponde in un altro modo alla domanda «che cosa basta?»: un anchor fissa
alcune condizioni e lascia variare liberamente tutte le altre feature, mentre
il positivo pertinente porta tutto il resto al valore di riferimento (la
baseline) e cerca la porzione minima dell'input che da sola conserva la
classe.

`````

## In pratica: i valori di Shapley calcolati da zero

Esistono librerie che calcolano tutto questo in due righe. Qui calcoleremo
invece i valori di Shapley da zero, provando a uno a uno tutti gli ordini come
nell'esempio con 10, 30, 20 e 50, e poi rifaremo i passaggi a mano, con carta
e penna. Questa volta le colonne sono tre invece di due, e cambia un solo
aspetto, il numero degli ordini: con due colonne erano due, con tre diventano
sei, perché la colonna che entra per prima si può scegliere in tre modi, la
seconda fra le due rimaste e la terza è obbligata ($3 \times 2
\times 1$).

Il modello giocattolo su cui faremo il calcolo è una formula inventata, con
tre colonne che chiameremo $x_0$, $x_1$ e $x_2$. La numerazione parte da zero
perché così fa Python, e quindi la «colonna 0» è la prima. La formula è

$$
f(x_0, x_1, x_2) = x_0 + 2\,x_1 + x_0\,x_2 .
$$

I suoi addendi sono tre. Il primo è la prima colonna così com'è; il secondo è
la seconda colonna raddoppiata; il terzo è il prodotto della prima colonna per
la terza, e quindi è diverso da zero solo se lo sono tutte e due. Questo terzo
addendo è un’interazione, come quella che nell'esempio dei prestiti faceva
arrivare il punteggio a 50 invece che a 40. Il modello è stato scelto proprio
per questo addendo: in presenza di un'interazione i meriti non sono ovvi.

Per «spegnere» una colonna useremo la più semplice delle tre scelte possibili,
il riferimento fisso: al posto del valore vero della colonna inseriremo uno
zero. Il caso da spiegare è quello in cui tutte e tre le colonne valgono $1$,
e la risposta base, cioè quella con tutte le colonne spente, è
$f(0,0,0) = 0$. Alla fine verificheremo l'efficienza: la somma dei tre meriti
deve essere esattamente la risposta vera meno la risposta base, cioè
$f(1,1,1) - f(0,0,0) = 4 - 0 = 4$.

```python
import itertools
from math import factorial
import numpy as np

# Un modello giocattolo con un'interazione: la feature 2 "conta" solo con la 0
def f(x):
    return x[0] + 2.0 * x[1] + x[0] * x[2]

# istanza da spiegare e riferimento (baseline) su cui "spegnere" le feature assenti
x = np.array([1.0, 1.0, 1.0])
r = np.array([0.0, 0.0, 0.0])
n = len(x)

# valore della coalizione S: le feature in S prendono il valore di x, le altre di r
def v(S):
    z = r.copy()
    for i in S:
        z[i] = x[i]
    return f(z)

# valori di Shapley per forza bruta: media dei contributi marginali su TUTTI gli ordini
phi = np.zeros(n)
for perm in itertools.permutations(range(n)):
    S = []
    for i in perm:
        prima = v(S)            # coalizione prima di aggiungere i
        S = S + [i]
        dopo = v(S)             # coalizione dopo aver aggiunto i
        phi[i] += dopo - prima  # contributo marginale di i in questo ordine
phi /= factorial(n)             # media sugli n! ordini

print("valori di Shapley:", np.round(phi, 3))
print("somma dei phi:     ", round(float(phi.sum()), 3))
print("f(x) - f(base):    ", round(float(f(x) - f(r)), 3))  # assioma di efficienza
```

```text
valori di Shapley: [1.5 2.  0.5]
somma dei phi:      4.0
f(x) - f(base):     4.0
```

Il programma stampa tre numeri: $1{,}5$, $2{,}0$ e $0{,}5$. Ci si aspetterebbe
piuttosto $1$ e $2$, i due coefficienti scritti nella formula, e niente per la
terza colonna, che nella formula non ha un coefficiente suo. Per capire perché
non è così, conviene rifare il calcolo con carta e penna, usando le quattro
proprietà una dopo l'altra.

Si comincia dall’additività: quando un calcolo è una somma, si può dividerlo in
pezzi, calcolare i meriti su ciascun pezzo e sommare i risultati. Qui i pezzi
sono i tre addendi, e su ciascuno il merito si vede a occhio. Per ogni addendo,
i tre numeri fra parentesi sono i meriti delle tre colonne, nell'ordine.

- $x_0$ da solo. In qualunque ordine, accendere la prima colonna porta questo
  addendo da $0$ a $1$, e le altre due colonne non lo modificano mai. Meriti:
  $(1,\;0,\;0)$.
- $2\,x_1$ da solo. Il ragionamento è lo stesso, ma il salto è di $2$ e
  spetta alla seconda colonna. Meriti: $(0,\;2,\;0)$.
- $x_0 x_2$ da solo. Qui serve il calcolo vero. Questo addendo vale
  $1$ se le colonne $0$ e $2$ sono accese entrambe, e $0$ in tutti gli altri
  casi. La colonna $1$ non lo modifica mai, quindi è un giocatore nullo e la
  si può togliere dal gioco, che diventa un gioco a due giocatori come quello
  dei prestiti. Se entra prima la colonna $0$, non aggiunge niente, perché
  l'altra è ancora spenta; poi entra la $2$ e aggiunge $1$. Se entra prima la
  $2$, non aggiunge niente; poi entra la $0$ e aggiunge $1$. La media per la
  colonna $0$ è $(0+1)/2 = 0{,}5$, e quella per la $2$ è uguale.
  Meriti: $(0{,}5,\;0,\;0{,}5)$.

A questo punto si sommano i meriti colonna per colonna: la prima prende
$1 + 0 + 0{,}5 = 1{,}5$, la seconda $0 + 2 + 0 = 2$, la terza
$0 + 0 + 0{,}5 = 0{,}5$. Sono i tre numeri stampati dal programma, ottenuti
senza programma. La terza colonna, che nella formula non aveva un
coefficiente suo, riceve comunque mezzo punto, e lo deve interamente
all'interazione.

La simmetria è intervenuta soltanto nel terzo pezzo. Dentro $x_0x_2$ le due
colonne hanno lo stesso ruolo, e per questo ricevono mezzo punto ciascuna;
nel calcolo completo, invece, hanno ruoli diversi, e infatti prendono
$1{,}5$ e $0{,}5$. L'additività permette di spezzare il calcolo, e solo dopo
averlo spezzato si può usare la simmetria, nel pezzo in cui vale.

Resta l’efficienza, che il programma verifica nelle sue ultime due stampe:
$1{,}5 + 2{,}0 + 0{,}5 = 4{,}0$ è esattamente la risposta vera meno la
risposta base.

Quanto al costo di calcolo, il lavoro si può contare in due modi, con gli
ordini di ingresso oppure con i gruppi di colonne da provare, e in entrambi i
casi cresce in modo esplosivo. Qui gli ordini sono sei e i gruppi otto. Con
dieci colonne gli ordini superano i tre milioni, con venti sono più di due
miliardi di miliardi, e con trenta i gruppi superano il miliardo. In pratica,
quindi, non si provano tutti: se ne prova un campione estratto a caso, oppure,
quando il modello è fatto di alberi, si usa TreeSHAP.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Una spiegazione locale riguarda *una* risposta sola, non il modello intero:
  risponde a «perché hanno detto no a *me*?», non a «che cosa conta in
  media?». Un modello può essere intricato dappertutto e semplice qui accanto,
  come la strada di montagna che da vicino sembra dritta.
- LIME inventa tanti casi-fantasma, chiede al modello che cosa risponderebbe
  per ciascuno e su questa nuvola costruisce un modello semplice, fatto di una
  somma, in cui i fantasmi più simili al caso da spiegare contano di più. Su
  una tabella i fantasmi nascono sparsi, e a renderli vicini è soltanto questo
  peso; su una fotografia sono la stessa immagine con qualche pezzo spento. I
  punti della somma sono la spiegazione. LIME funziona con qualunque modello,
  ma è instabile: rilanciato sullo stesso caso dà numeri diversi, e la
  spiegazione cambia anche a seconda di quanto largo si prende il vicinato e di
  come si è deciso di dividere il caso in parti.
- I valori di Shapley (una formula del 1953, nata per dividere fra i soci il
  guadagno di un'impresa) ripartiscono fra le colonne lo scarto fra la
  risposta su questo caso e la risposta base, cioè quella che il modello dà
  quando non sa niente. La quota di ogni colonna è la media di quanto
  aggiunge, su tutti gli ordini in cui le colonne possono entrare in campo: è
  il calcolo con 10, 30, 20 e 50.
- Sono l'unico modo di dividere che rispetta quattro richieste ragionevoli: la
  somma torna senza avanzi; chi svolge lo stesso ruolo riceve lo stesso merito;
  chi non aggiunge mai niente riceve zero; se un calcolo è una somma, si può
  dividerlo in pezzi, calcolare i meriti su ciascuno e poi sommarli. Prima,
  però, bisogna stabilire che cosa significa «non far sapere» una colonna al
  modello, e questa decisione sposta i meriti e, se al posto del valore vero si
  mette un valore fisso, anche la risposta base.
- SHAP è il modo di calcolarli in tempi ragionevoli, perché provare tutte le
  combinazioni è impossibile: se il modello è una scatola chiusa qualsiasi ne
  prova solo alcune, se è fatto di alberi ne sfrutta la forma per calcolarli in
  modo esatto. Il risultato si legge nel grafico a cascata, una barra per
  colonna. Resta una riserva: spegnendo alcune caselle e non altre si finisce
  per interrogare il modello su clienti che non esistono, e fra due colonne che
  dicono la stessa cosa il merito va tutto a quella che il modello guarda.
- I controfattuali dicono qual è la modifica più piccola che avrebbe ribaltato
  la risposta («se il tuo reddito fosse stato di 30 000 € invece che di 24 000,
  la risposta sarebbe stata sì»): una via d'uscita concreta, purché resti
  vicina alla situazione reale e riguardi qualcosa su cui si può agire. Un
  controfattuale da solo, però, indica una strada soltanto, e per questo
  conviene chiederne alcuni, premiando quelli diversi fra loro. E vale per il
  modello che l'ha prodotto, non per un altro modello accurato quanto lui.
- Gli anchor sostituiscono i numeri con una regola («finché il reddito supera i
  30 000 €, la risposta è quasi sempre sì») e ne dichiarano i limiti: la
  precisione, cioè quanto spesso la regola indovina la risposta del modello, e
  la copertura, cioè a quanti casi si applica. A differenza di LIME, dicono in
  quali casi la risposta resta quasi sempre la stessa. Indovinare il modello,
  però, non vuol dire avere ragione.
- I positivi e i negativi pertinenti sono le due domande del tre e dell'otto:
  quali tratti bastano perché resti un tre, e quale tratto, se ci fosse, lo
  farebbe diventare un otto. La seconda domanda è il modo in cui le persone
  spiegano le cose, ed è la forma del ragionamento medico.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Una spiegazione locale riguarda *una* predizione $f(\mathbf{x}_0)$, non
  l'intero modello: risponde a «perché *questo* caso?», mentre l'importanza
  globale della sezione sui modelli trasparenti rispondeva a «che cosa conta
  in media?».
- LIME {cite}`ribeiro2016why` approssima il modello con un surrogato lineare,
  definito su una rappresentazione interpretabile binaria (superpixel, parole,
  intervalli) e adattato a punti perturbati pesati per prossimità. Sui dati in
  tabella, nell'implementazione degli autori, la località la introduce il
  peso $\pi_{\mathbf{x}_0}$, non il campionamento. È model-agnostic ma
  instabile, e sensibile alla larghezza del vicinato e alla segmentazione
  scelta; l'instabilità si misura rilanciandolo e confrontando le feature in
  testa.
- I valori di Shapley (teoria dei giochi, 1953) ripartiscono fra le feature lo
  scarto fra la predizione $f(\mathbf{x}_0)$ e la risposta base, cioè quella
  del modello quando non sa nulla delle feature; la quota di
  ciascuna è la media dei suoi contributi marginali su tutti gli ordini di
  ingresso. Sono l'unica attribuzione che soddisfa efficienza, simmetria,
  giocatore nullo e additività, una volta stabilito che cosa significa «non
  far sapere» una feature al modello: questa decisione cambia il gioco $v$
  (con un riferimento fisso, anche la risposta base), e con esso le
  attribuzioni.
- SHAP {cite}`lundberg2017unified` li stima in modo efficiente con KernelSHAP
  (agnostico rispetto al modello) e TreeSHAP (esatto per gli alberi), e si
  legge con il grafico a cascata (*waterfall*), il *force plot* e il
  *beeswarm*. La consistenza è una proprietà dei valori di Shapley, e quindi
  di ogni loro calcolo esatto. KernelSHAP approssima
  $v(S)$ con l'attesa marginale, cioè assume le feature indipendenti: con
  feature correlate le sue attribuzioni divergono da quelle condizionali
  {cite}`aas2021explaining`.
- I controfattuali {cite}`wachter2017counterfactual` indicano la modifica
  minima e azionabile che ribalterebbe la decisione; sono lo stesso problema
  matematico degli esempi avversari {cite}`goodfellow2015explaining`, con
  intento opposto: spiegare invece di ingannare. Con distanza $L_1$ e modello
  lineare il minimo muove una voce sola; DiCE {cite}`mothilal2020explaining`
  cerca $k$ controfattuali insieme, premiando la diversità con
  $\det\mathbf{K}$. In presenza di molteplicità predittiva un controfattuale
  può non valere per un modello quasi equivalente
  {cite}`pawelczyk2020counterfactual`.
- Gli anchor {cite}`ribeiro2018anchors` sostituiscono i pesi con una regola e
  ne dichiarano i limiti: la *precisione* (quanto spesso la regola riproduce la
  predizione del modello, garantita con confidenza $1 - \delta$) e la
  *copertura* (a quanti casi si applica). Delimitano una zona in cui la
  risposta resta quasi sempre la stessa, cosa che LIME non fa.
- Il CEM {cite}`dhurandhar2018explanations` distingue i positivi pertinenti
  (che cosa basta perché la risposta sia questa) dai negativi pertinenti (che
  cosa, assente, la tiene ferma). Il negativo pertinente è un controfattuale
  additivo; il positivo pertinente è la porzione minima che basta da sola,
  con il resto cancellato, mentre un anchor fissa alcune condizioni e lascia
  variare tutto il resto.
```

`````

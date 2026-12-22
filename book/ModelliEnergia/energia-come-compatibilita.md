---
titolo_ricerca: "Energy-based learning: la cornice di LeCun"
descrizione: "L'energia come misura di compatibilità fra dati, nella cornice di
  LeCun e colleghi: che cos'è il collasso e quali famiglie di rimedi esistono."
---
# L'energia come compatibilità: la cornice di LeCun

Nel 2006 Yann LeCun, con Sumit Chopra, Raia Hadsell, Marc'Aurelio Ranzato e Fu
Jie Huang, pubblica un lungo articolo didattico {cite}`lecun2006tutorial` che
percorre la strada inversa rispetto a quella di Hopfield. Hopfield aveva
costruito una rete a energia; LeCun e colleghi mostrano invece che *quasi ogni
modello di apprendimento può essere letto come una funzione di energia*.

L'idea, di una generalità sorprendente, consiste nell'assegnare l'energia non a
una configurazione sola ma a una coppia: da una parte il dato che si osserva
(una foto, una frase, il presente), dall'altra una risposta possibile (la
parola che descrive la foto, la traduzione della frase, il fotogramma
successivo). L'energia è bassa se i due elementi sono **compatibili**, cioè se
stanno bene insieme, ed è alta se non hanno niente a che fare l'uno con
l'altro. Ad esempio, la foto di un gatto insieme alla parola «gatto» ha
energia bassa; la stessa foto insieme alla parola «aeroplano» ha energia alta.
In simboli l'energia si scrive $E(\mathbf{x}, y)$, dove $\mathbf{x}$ è il dato
osservato e $y$ la risposta candidata.

[Rispondere, allora, significa cercare la risposta che rende minima
l'energia]{.pt-matita}. Imparare significa invece dare forma al paesaggio
dell'energia: abbassare l'energia delle coppie giuste e alzarla, o mantenerla
alta, su quelle sbagliate. Questa cornice è molto più ampia di quanto sembri,
perché toglie un vincolo pesante, quello della normalizzazione: i valori
dell'energia non devono diventare probabilità che sommano a uno su tutte le
risposte possibili.

`````{tab} Elementare

A una festa a coppie c’è un buttafuori. Il suo compito è giudicare la coppia
che ha davanti: se i due stanno bene insieme passano, altrimenti no. Per farlo
non gli serve conoscere tutte le persone della città, né compilare una
classifica di tutti gli abbinamenti possibili, con le percentuali esatte che
sommano a cento: gli basta un giudizio, una coppia alla volta.

Un modello a energia è proprio questo buttafuori. Un modello probabilistico,
invece, deve dare la *probabilità* di ogni risposta possibile, e questo è un
lavoro immane: per dire che una risposta ha il 70% di probabilità devi aver
considerato anche tutte le altre. Dire «questa coppia sì, quella no» è
enormemente più semplice, e per moltissimi compiti basta.

Rispondere, però, è un lavoro diverso. Portagli una persona sola e chiedigli
con chi dovrebbe entrare: adesso deve scorrere la fila e tenersi il candidato
migliore fra quelli che ha visto. Un giudizio è rapido, ma mille giudizi
richiedono mille volte il tempo, e quando i candidati sono tutte le frasi
possibili la fila non finisce mai. Poiché non arriva in fondo alla fila, il
buttafuori ti consegna il migliore fra quelli che ha guardato, e nessuno può
giurare che più indietro non ce ne fosse uno più adatto. Fare a meno delle
percentuali è un vantaggio reale, ma non toglie il tempo che serve a scorrere
la fila.

Il buttafuori e la carta geografica in rilievo, dove ogni punto è una risposta
possibile, descrivono la stessa cosa. Il giudizio del buttafuori su una coppia
è l'altezza di quella coppia sulla carta, bassa se i due stanno bene insieme;
scorrere la fila per tenersi il migliore equivale quindi a cercare il punto più
basso. Quando i candidati sono tanti e simili fra loro, come i punti di una
carta, invece di guardarli uno a uno si lascia rotolare una pallina, che arriva
in fretta in una valle. Quella valle, però, è la più vicina, e non sempre è la
più bassa.

C'è poi un pericolo, che si chiama collasso. Il buttafuori pigro
ha scoperto la scorciatoia perfetta, cioè dire sempre di sì: chiunque si
presenti, passa. Nessuna coppia si lamenta mai, ma il suo giudizio non vale più
niente. Allo stesso modo, se durante l'addestramento premi il modello solo
quando dà energia bassa alle coppie giuste, la soluzione più comoda per lui è
dare energia bassa a tutto. I rimedi sono due: si può istruire il buttafuori,
oppure cambiargli la porta.

`````

`````{tab} Superiore

Un modello a energia (*energy-based model*, EBM) è una funzione
$E_\theta(\mathbf{x}, y)$ a valori reali, con parametri $\theta$, che misura
quanto $\mathbf{x} \in \mathcal{X}$ e $y \in \mathcal{Y}$ siano compatibili:
assume valori bassi sulle coppie compatibili e alti sulle altre. L'inferenza è
un problema di ottimizzazione:

$$
\hat{y} = \arg\min_{y \in \mathcal{Y}} E_\theta(\mathbf{x}, y),
$$

dove $\hat{y}$ è la risposta predetta. Non compare nessuna somma su
$\mathcal{Y}$, soltanto la ricerca di un minimo. Questa ricerca, però, ha i
suoi limiti. Anzitutto il minimo esiste sotto alcune ipotesi (continuità di
$E_\theta$ e compattezza di $\mathcal{Y}$, o coercività dell'energia); inoltre,
quando $\mathcal{Y}$ è ad alta dimensione, trovarlo è a sua volta
un'ottimizzazione non convessa, con gli stessi minimi locali già incontrati.
Il vantaggio, dunque, è soltanto quello di non dover sommare su
$\mathcal{Y}$: l'inferenza non diventa per questo priva di costo. Un modello
probabilistico si ottiene come caso particolare tramite la distribuzione di
Gibbs:

$$
P_\theta(y \mid \mathbf{x}) = \frac{e^{-\beta E_\theta(\mathbf{x}, y)}}
{\displaystyle\int_{\mathcal{Y}} e^{-\beta E_\theta(\mathbf{x}, y')} \, dy'},
$$

dove $\beta > 0$ è una temperatura inversa e il denominatore è la funzione di
partizione condizionata $Z_\theta(\mathbf{x})$, cioè l'integrale (o la somma)
su *tutte* le risposte possibili. Il termine è analogo alla $Z(\theta)$ della
sezione {doc}`Oltre la partizione </ModelliEnergia/oltre-la-partizione>`, ma
non è lo stesso oggetto: lì si integrava sui dati, qui sulle risposte. Quando
$\mathcal{Y}$ è grande o continuo e ad alta dimensione (una risposta che è
un'immagine, un video, una frase), $Z_\theta(\mathbf{x})$ può addirittura non
esistere, e quando esiste è in generale intrattabile: è lo stesso ostacolo già
descritto per $Z(\theta)$.

La tesi del tutorial è che per decidere, ordinare o pianificare serve soltanto
l’$\arg\min$, che non ha bisogno di $Z$, e che rinunciare alla normalizzazione
dà un vantaggio computazionale senza comportare una perdita.

Due esempi, presi dal tutorial stesso, rendono concrete queste definizioni. Il
primo è un classificatore a $K$ classi con logit
$f_\theta(\mathbf{x}) \in \mathbb{R}^K$, che corrisponde all'energia
$E_\theta(\mathbf{x}, y) = -f_\theta(\mathbf{x})[y]$: l’$\arg\min_y E$ è la
classe con il logit più alto, e la distribuzione di Gibbs con $\beta = 1$ è la
softmax. In questo caso la partizione condizionata
$Z_\theta(\mathbf{x}) = \sum_{y=1}^{K} e^{f_\theta(\mathbf{x})[y]}$ ha $K$
termini, e l'ostacolo non si presenta: il calcolo è semplice perché
$\mathcal{Y}$ è piccolo e discreto. Il secondo esempio è una regressione,
$E_\theta(\mathbf{x}, y) = \lVert y - g_\theta(\mathbf{x}) \rVert^2$, con
$\arg\min_y E = g_\theta(\mathbf{x})$.

Quando c'è anche una variabile latente $\mathbf{z}$, cioè non osservata, la si
elimina prendendo il minimo, $E_\theta(\mathbf{x}, y) = \min_{\mathbf{z}}
E_\theta(\mathbf{x}, y, \mathbf{z})$. A temperatura finita si usa invece
l’*energia libera* $F_\beta(\mathbf{x}, y) = -\tfrac{1}{\beta} \log \int
e^{-\beta E_\theta(\mathbf{x}, y, \mathbf{z})}\, d\mathbf{z}$, che per
$\beta \to \infty$ tende al minimo {cite}`lecun2006tutorial`.

`````

Due modelli già incontrati rientrano in questa cornice, in modi diversi. La
macchina di Boltzmann è il caso più semplice: costruisce sull'energia una
probabilità, cioè compie proprio il passaggio di cui la cornice fa a meno.

La memoria di Hopfield, invece, vi rientra con una differenza. La sua energia
ha un solo argomento, lo stato della rete, e l'indizio rovinato non compare
nell'energia: stabilisce soltanto da dove parte la discesa. La risposta è il
minimo locale in cui si ferma la discesa iniziata da quel punto, e non il
minimo globale, perché altrimenti la rete restituirebbe sempre lo stesso
ricordo, qualunque indizio le si desse.

Del resto, che la risposta possa non essere la migliore in assoluto non è un
difetto, e l'articolo stesso lo prevede: in molte situazioni reali un modello
che cerca la risposta ne trova una approssimata, che può coincidere con il
minimo globale oppure no.

## Il collasso, e le due famiglie di rimedi

Il **collasso** (*collapse*) è la situazione in cui l'energia è bassa
dappertutto e il modello accetta qualunque coppia. Lo si previene a due
livelli: nella forma del modello e nel modo in cui lo si addestra. Per
addestrare il modello gli si mostra una coppia, si guarda quale energia le
assegna e si correggono i parametri perché quell'energia si avvicini a quella
desiderata. La regola che stabilisce di quanto il modello ha sbagliato, cioè
la funzione di perdita, si può scegliere in molti modi, e per un modello di
forma qualunque è questa scelta a decidere se il collasso può avvenire oppure
no.

L'articolo di LeCun passa in rassegna queste regole una per una e, nella
tabella che le riassume, indica per ciascuna quale differenza di energia la
regola pretende fra una coppia giusta e una sbagliata per tenere lontano il
collasso. Questa differenza si chiama **margine** (*margin*). Su una superficie
piatta l'energia è uguale dappertutto e le differenze sono nulle, quindi una
regola che pretende un margine, per quanto piccolo, la esclude per costruzione.

La prima regola della rassegna è anche la più ingenua: si limita ad abbassare
l'energia sui dati veri, senza intervenire su nessun'altra coppia. Alla voce
«margine» l'articolo scrive «none», nessuno {cite}`lecun2006tutorial`: con
un'architettura qualunque, questa regola non protegge affatto dal collasso
(l'articolo mostra poi alcune architetture speciali in cui funziona lo
stesso). Il difetto è tutt'altro che una sottigliezza da manuale avanzato: la
questione del collasso torna, insieme alle misure che permettono di
accorgersene, nella sezione {doc}`Perché non collassa, e come si fa a saperlo
</AutoSupervisione/collasso-e-misura>`.

`````{tab} Elementare

Come si costringe il buttafuori a giudicare sul serio? I modi sono due, ed è
bene tenerli distinti, perché la discussione di questi anni ruota intorno alla
scelta fra l'uno e l'altro.

Il primo modo consiste nel portargli davanti anche le coppie sbagliate e
pretendere che le respinga. Queste coppie, costruite apposta per essere
respinte, nel gergo del campo si chiamano **controesempi**. Il metodo
funziona, ma ha un difetto che si vede appena le coppie possibili diventano
tante: quanti controesempi devi mostrargli? Per ogni coppia giusta esiste un
numero enorme di coppie sbagliate, e mostrargliene un pugno alla volta è come
puntellare un tendone con tre paletti.

I controesempi, però, non sono tutti uguali. Quello che insegna qualcosa è la
coppia sbagliata che al buttafuori sembra la più giusta di tutte: l'impostore
più convincente. Per trovarlo bisogna passare in rassegna la fila, cioè fare lo
stesso lavoro che serve per rispondere, e la ricerca va ripetuta a ogni passo
dell'addestramento. Il difetto, quindi, è doppio: [i controesempi servono a
migliaia, e trovarne uno buono richiede tanto lavoro quanto rispondere a una
domanda]{.pt-matita}.

Il secondo modo consiste nel cambiare la porta invece di istruire il
buttafuori. Se al posto della porta c'è una fessura, la folla non può passare
tutta, qualunque cosa lui dica. In altri termini, si costruisce il modello in
modo che il numero di risposte a cui *può* dare energia bassa sia limitato fin
dall'inizio. Un esempio concreto è obbligarlo a riassumere ogni coppia in un
disegno di dieci tratti, e a lasciarla entrare solo se, partendo dal riassunto,
riesce a ricostruirne una copia somigliante. Con dieci tratti si ricostruiscono
bene soltanto le coppie che seguono le regolarità di quelle viste tante volte,
mentre le altre vengono male per forza: anche volendo, il modello non può dire
di sì a tutte, e non serve andare a cercare nessun controesempio.

Il primo metodo non regge quando le risposte possibili sono tantissime: se la
risposta è una foto, le foto possibili sono più di quante se ne possano
contare. Su questo argomento poggia la proposta di LeCun per i *world model*,
cioè i modelli che si costruiscono un'idea di come funziona il mondo per
poterlo prevedere, trattati nel {doc}`capitolo sui world model
</WorldModels/overview>`.

`````

`````{tab} Superiore

Le contromisure si dividono in due famiglie, secondo la distinzione che LeCun
ha reso canonica nel documento programmatico (*position paper*) del 2022
{cite}`lecun2022path`, e che è diventata il vocabolario corrente del campo.

I **metodi contrastivi** alzano esplicitamente l'energia delle risposte
sbagliate. A questo scopo il tutorial definisce la *most offending incorrect
answer* $\bar{y}$, cioè la risposta scorretta con l'energia più bassa, la più
insidiosa, e su di essa costruisce le loss a margine, per esempio la hinge

$$
\ell = \max\!\big(0,\; m + E_\theta(\mathbf{x}, y) - E_\theta(\mathbf{x}, \bar{y})\big),
$$

dove $m > 0$ è il margine preteso fra la coppia giusta e quella sbagliata.
Questa costruzione ha un costo che di solito non si dichiara: $\bar{y}$ è a sua
volta un $\arg\min$ su $\mathcal{Y}$, cioè richiede un'inferenza completa a
ogni passo di addestramento. I difetti dei metodi contrastivi sono quindi due:
in alta dimensione i controesempi non bastano mai, e trovarne uno *buono* ha lo
stesso costo di un'inferenza.

Alla stessa famiglia appartiene la massima verosimiglianza. Il suo termine
contrastivo è la log-partizione, che solleva l'energia di *ogni* risposta con
forza proporzionale alla probabilità che il modello le assegna; nel limite
$\beta \to \infty$ la loss NLL degenera nella loss del percettrone
generalizzato, che solleva l'energia di una sola risposta, quella a energia
minima {cite}`lecun2006tutorial`. Contrastive divergence, NCE e le loss a
margine risolvono in modi diversi uno stesso problema: di quali risposte alzare
l'energia, e con quale forza.

Nella tabella delle loss del tutorial l'energy loss ha margine «none», il
percettrone generalizzato e LVQ2 hanno margine nullo, e tutte le altre (la
hinge con margine $m$, la log-verosimiglianza negativa per ogni $\beta$) hanno
un margine strettamente positivo {cite}`lecun2006tutorial`. Il percettrone
alza l'energia della risposta data dal modello, eppure non crea alcuna
differenza di energia fra quella giusta e le altre. L'articolo avverte che,
come l'energy loss, può produrre superfici piatte se l'architettura lo
permette. [A proteggere dal collasso, quindi, è il margine
positivo]{.pt-matita}: alzare altre energie, da solo, non basta.

I **metodi regolarizzati o architetturali** impediscono il collasso per
costruzione: invece di alzare l'energia punto per punto, limitano il *volume*
dello spazio a bassa energia. Questo limite si ottiene con colli di bottiglia
sulle variabili latenti, vincoli di sparsità, quantizzazione dei codici (il
{doc}`VQ-VAE dei codec neurali
</Audio/codec-neurali>` è esattamente questo) e termini che impongono varianza
o decorrelazione alle rappresentazioni. L'idea è che un modello con pochi
gradi di libertà non *può* dare energia bassa a tutto, e allora non serve alcun
controesempio per impedirglielo.

Questa è la famiglia su cui LeCun scommette per i world model. In un world
model la variabile latente $\mathbf{z}$ assorbe la parte imprevedibile della
risposta, e l'energia della coppia si ottiene prendendo il minimo su
$\mathbf{z}$, come nella definizione della variabile latente: limitare il
contenuto informativo di $\mathbf{z}$ è a sua volta un vincolo di volume. La
{doc}`sezione sulla JEPA </WorldModels/jepa>` ne scrive l'energia e mostra come
si difenda dal collasso senza costruire un solo controesempio.

`````

Le famiglie di rimedi sono dunque due, e quale sia quella giusta non è affatto
deciso. La questione compare anche nell'elenco che LeCun ripete nelle sue
conferenze, quello delle quattro cose a cui il campo dovrebbe rinunciare: è la
terza delle quattro, e la sezione sui {doc}`paesaggi di oggi
</ModelliEnergia/paesaggi-di-oggi>` la riprende insieme alle altre.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello a energia giudica le coppie: dice se due cose stanno bene insieme
  oppure no. È il buttafuori davanti alla festa, a cui basta un giudizio alla
  volta: non deve conoscere tutta la città, né compilare la classifica di
  tutti gli abbinamenti possibili con le percentuali esatte.
- Rispondere, allora, vuol dire cercare la risposta che sta meglio con quello
  che si ha davanti. Imparare vuol dire abbassare il terreno sotto le coppie
  giuste e alzarlo sotto quelle sbagliate.
- Il pericolo si chiama collasso: è il buttafuori pigro che dice sempre di sì.
  Se durante l'addestramento si premia soltanto il sì alle coppie giuste, la
  scorciatoia perfetta è dire di sì a tutti: nessuno si lamenta, ma il
  giudizio non vale più niente.
- I rimedi sono due, e la scelta fra loro è una discussione ancora aperta. Il
  primo è mostrargli anche le coppie sbagliate e pretendere che le respinga; il
  secondo è stringere la porta, cioè costruire il modello in modo che dire di
  sì a tutti gli sia fisicamente impossibile. Il primo ha due difetti: le
  coppie sbagliate sono quasi sempre troppe da mostrare, e trovare quelle che
  insegnano qualcosa richiede tanto lavoro quanto rispondere. Il secondo è la
  scommessa di LeCun per i world model.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- La cornice dell’energy-based learning {cite}`lecun2006tutorial`: quasi ogni
  modello si legge come una $E(\mathbf{x}, y)$ che misura la compatibilità fra
  input e risposta; inferire è $\arg\min_y E$, imparare è abbassare l'energia
  delle coppie giuste e alzarla su quelle sbagliate. I modelli probabilistici
  sono il caso particolare normalizzato, e $Z$ è il costo che conviene evitare.
- Il pericolo è il collasso, cioè un'energia bassa ovunque. Nella tabella
  delle loss del tutorial, quella che si limita ad abbassare l'energia sui dati
  ha margine «none»: con un'architettura qualunque non protegge affatto.
- Due famiglie di rimedi: i metodi contrastivi (alzare l'energia delle risposte
  sbagliate, a partire dalla *most offending incorrect answer*) e quelli
  regolarizzati o architetturali (limitare per costruzione il volume dello
  spazio a bassa energia). In alta dimensione i primi hanno due difetti, perché
  i controesempi non bastano mai e trovarne uno buono richiede un'inferenza; i
  secondi sono la scommessa di LeCun per i world model.
- Vista in questa cornice, la massima verosimiglianza è un metodo contrastivo:
  solleva l'energia di tutte le risposte, pesandole con la loro probabilità.
  Questo spiega il suo costo, e perché si cerchi di sostituirla.
```
`````

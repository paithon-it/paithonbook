---
titolo_ricerca: "Energy-based model: un numero al posto di una probabilità"
descrizione: "Come funzionano i modelli a energia: un numero che dice quanto un
  dato è plausibile, il paesaggio che ne deriva e i quattro nomi dello stesso
  oggetto."
---
# Modelli a energia

```{image} ../figures/aperture/modelli-energia.png
:class: pt-apertura only-light
:width: 100%
:alt: Colline e valli viste di lato, con una pallina ferma nel fondo della valle più profonda.
```

```{image} ../figures/aperture/modelli-energia-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Colline e valli viste di lato, con una pallina ferma nel fondo della valle più profonda.
```

L'8 ottobre 2024 l'Accademia reale svedese delle scienze annuncia il premio
Nobel per la fisica: lo assegna a John Hopfield e Geoffrey Hinton «per scoperte
e invenzioni fondamentali che rendono possibile l'apprendimento automatico con
reti neurali artificiali». La notizia lascia perplessi molti addetti ai lavori,
a cominciare dallo stesso Hinton, che, raggiunto al telefono in un albergo
della California, si dice sbalordito. Per giorni circola la stessa domanda:
che cosa c'entra la *fisica*? Hopfield e Hinton non hanno scoperto particelle
né misurato onde gravitazionali, ma hanno costruito reti neurali.

La risposta della giuria è fondata, e conduce direttamente ai modelli a
energia. Le reti premiate hanno la stessa struttura matematica di un modello
fisico, quello con cui i fisici descrivono una calamita e che porta il nome di
Ernst Ising. In queste reti, a ogni **configurazione** dei neuroni, cioè a ogni
modo in cui i neuroni possono essere accesi e spenti, è associato un numero, e
quel numero si chiama **energia**.

La parola «energia» viene dalla fisica, ma qui non indica la corrente che
accende una lampadina né le calorie di un piatto di pasta: non è una sostanza
che la rete possiede e consuma. È un numero che il modello assegna a ogni
risposta possibile, basso se la risposta è sensata e alto se è assurda. Lo si
sarebbe potuto chiamare punteggio, stranezza o altezza. Si chiama energia per
due motivi. Il primo è che la formula che lo calcola è identica a quella del
modello di Ising, di cui la {doc}`sezione sulla
memoria associativa </ModelliEnergia/memoria-associativa>` racconta l'origine.
Il secondo è che la parola porta con sé un'immagine utile: le risposte buone
stanno sul fondo di una valle.

Energia è la prima di quattro parole prese in prestito dalla fisica. Le altre
tre sono temperatura, partizione e spin, e ciascuna si spiega nel punto in cui
compare.

Mettere le risposte buone in basso è una convenzione, la stessa della fisica, e
si sarebbe potuto scegliere il verso opposto. La convenzione è però comoda,
perché nella rete di Hopfield ogni aggiornamento lascia l'energia invariata
oppure la abbassa. *Ricordare* significa allora scendere in un minimo, e
*imparare* significa modificare i pesi in modo che i minimi cadano sui dati,
cioè scavare valli nei punti in cui vogliamo che la rete vada a finire. Nella
macchina di Boltzmann e nei modelli che la seguono, invece, la discesa è
soltanto la tendenza media di una dinamica che ogni tanto risale.

Quarant'anni dopo quelle reti, il linguaggio dell'energia è ancora in uso. Yann
LeCun lo ha scelto per scrivere la sua proposta per l'AI che verrà, e con lo
stesso linguaggio si descrive, a meno di una riparametrizzazione,
l'addestramento dei modelli di diffusione. Permette infine di confrontare due
risposte senza calcolare la costante che trasformerebbe i punteggi in
probabilità, cioè la parte più onerosa dei modelli probabilistici.

In questo capitolo non si normalizza, cioè non si impone che le
probabilità di tutte le configurazioni sommino a uno: si tiene l'energia così
com'è. È la strada opposta a quella dei modelli a {doc}`verosimiglianza esatta
</VerosimiglianzaEsatta/overview>`.

## Un numero al posto di una probabilità

```{figure} ../figures/oltre-il-gradiente.svg
:name: fig-paesaggio-energia
:alt: "Un paesaggio di energia con più valli di profondità diversa. Una pallina che segue soltanto la discesa resta intrappolata nella prima valle che incontra, poco profonda. Una traiettoria tratteggiata mostra invece un percorso che accetta di risalire ogni tanto e riesce così a raggiungere la valle più profonda."
:width: 92%

Il paesaggio dei modelli a energia. In orizzontale (nel disegno, «spazio delle
soluzioni») stanno tutte le risposte possibili, una accanto all'altra; in basso
quelle sensate, in alto quelle assurde. La pallina di sinistra si limita a
scendere e si ferma nella prima conca che trova; quella tratteggiata ogni tanto
accetta di risalire, e così passa in un'altra valle. Le due mosse servono a due
problemi diversi.
```

Le due mosse della {numref}`fig-paesaggio-energia` sono quelle della ricerca
locale, già incontrate nella {doc}`sezione sulla ricerca senza un modello del
mondo </Ricerca/quando-il-mondo-non-si-conosce>`. La prima è la salita (*hill
climbing*), che accetta soltanto le mosse che migliorano. Qui le risposte buone
stanno in basso, quindi la salita in realtà scende, ma ha conservato il suo
nome. La seconda è la ricottura simulata (*simulated annealing*), che accetta
anche le mosse che alzano l'energia, ma non sempre: una mossa che la alza di
$\Delta E > 0$ viene accettata con probabilità $e^{-\Delta E / T}$, e col
passare del tempo l'algoritmo abbassa $T$
{cite}`kirkpatrick1983optimization`. Finché $T$ è alta, la pallina riesce a
uscire anche dalle conche in cui era finita per sbaglio.

Il nome «ricottura» viene dalla lavorazione dei metalli. Il fabbro scalda un
pezzo di metallo e lo lascia raffreddare lentamente, invece di immergerlo
nell'acqua, perché con un raffreddamento lento gli atomi hanno il tempo di
sistemarsi bene. Sulla stessa idea sono costruite le macchine di Boltzmann, che
usano una regola di accettazione diversa ma portano alla stessa distribuzione
d'equilibrio.

La seconda parola presa in prestito dalla fisica è la temperatura, la «T» del
disegno. Qui non ha niente a che fare con il caldo o con un termometro: $T > 0$
è il parametro che stabilisce quanto spesso si accetta una mossa che alza
l'energia. Per $T \to 0$ si accettano soltanto le discese; per $T$ grande passa
quasi ogni mossa, e la pallina salta dappertutto. Nella {doc}`sezione sulle
macchine di Boltzmann </ModelliEnergia/boltzmann>` la temperatura svolge anche
un secondo compito: trasforma le altezze del paesaggio in probabilità.

La mossa che accetta di risalire anticipa una distinzione che attraversa i
modelli a energia, fra ottimizzare e campionare. Un classificatore o un
regressore, ad esempio, *ottimizzano*: cercano la risposta migliore e si
fermano lì, come fa la rete di Hopfield. Dalla macchina di Boltzmann in poi,
invece, molti modelli a energia *campionano*: producono una risposta alla
volta, estratta in modo che a lungo andare le risposte buone escano spesso,
quelle mediocri ogni tanto e quelle assurde quasi mai, ciascuna con la
frequenza che il paesaggio prescrive. Per riuscirci devono accettare di
peggiorare per un tratto, perché è l'unico modo di uscire da una valle e
raggiungerne un'altra. Campionano anche i modelli autoregressivi, i flussi e i
modelli di diffusione, e questi ultimi lo fanno con una dinamica simile a
quella dei modelli a energia.

Un modello probabilistico assegna a ogni configurazione $\mathbf{x}$ una
probabilità $p(\mathbf{x}) \ge 0$, e le probabilità di tutte le configurazioni
devono sommare a uno (o avere integrale uno, se le configurazioni sono
continue).
Per valutare una sola configurazione, quindi, bisogna tener conto di tutte le
altre, a meno che il modello non sia costruito apposta perché la somma valga
uno da sé. Un modello a energia, invece, rinuncia a questo vincolo: assegna a
ogni configurazione (un'immagine, una frase, uno stato della rete)
un'energia, e [chiede soltanto che le configurazioni sensate stiano in basso e
le altre in alto]{.pt-matita}.

`````{tab} Elementare

Passa un dito su una carta geografica in rilievo: senti le valli e le cime.
Ogni punto della carta è una risposta possibile alla tua domanda, per esempio
una faccia, una frase o il fotogramma che verrà. L'altezza del punto è la sua
energia, e dice quanto la risposta è insensata: le risposte buone stanno nelle
valli, quelle assurde in cima ai monti.

Rispondere significa appoggiare una pallina sulla carta, lasciarla rotolare e
guardare dove si ferma. Le risposte buone stanno in basso proprio per questo:
la pallina ci scende da sola, senza che nessuno la guidi, mentre in cima a un
monte non resta ferma. Così non serve cercare le risposte una per una.
Imparare significa scavare il paesaggio finché le valli non si trovano nei
punti giusti.

Dalla carta si possono ricavare anche delle percentuali. Scuoti la carta e
lascia girare la pallina per un'ora: la forza con cui scuoti è la temperatura.
Con scossoni forti la pallina salta dappertutto, con scossoni deboli resta nei
fondovalle. Passa un po’ per tutti i punti, ma in quelli bassi si trattiene
molto più a lungo che in cima: la parte dell'ora che trascorre in un punto è la
percentuale di quella risposta. Altezze e percentuali dicono la stessa cosa in
due lingue diverse.

Tradurre dall'una all'altra, però, è faticoso. Se ti chiedo «che probabilità
c'è che dietro l'angolo ci sia un gatto?» e voglio una percentuale onesta, per
rispondere devi aver messo in conto tutto quello che un gatto non è: cani,
biciclette, cassonetti, qualunque cosa esista. Per dire «70%» di una risposta
bisogna aver pesato tutte le altre, e nessuno riesce a misurare per intero una
carta così grande, disegnata liberamente. Ci si riesce solo se la carta è
disegnata apposta in modo che le percentuali sommino a cento senza misurare
niente, e un disegno così obbligato ha i suoi limiti.

Se invece ti chiedo soltanto «gatto o cassonetto, quale delle due risposte è
più sensata?», ti basta confrontare due altezze sulla carta: a una domanda
locale come questa si risponde senza mai fare il giro del mondo.

`````

`````{tab} Superiore

Un **modello a energia** (*energy-based model*, EBM) è una funzione scalare
$E_\theta(\mathbf{x})$ con parametri $\theta$, che assume valori bassi dove i
dati sono plausibili e alti altrove. Quando occorre distinguere le variabili
osservate $\mathbf{x}$ da quelle da predire $y$, si scrive
$E_\theta(\mathbf{x}, y)$. L'inferenza è allora un'ottimizzazione,

$$
\hat{y} = \arg\min_{y \in \mathcal{Y}} E_\theta(\mathbf{x}, y),
$$

dove $\hat{y}$ è la risposta predetta e $\mathcal{Y}$ l'insieme delle risposte
ammissibili. Non serve alcuna somma su $\mathcal{Y}$: basta la ricerca del
minimo.

Il legame con la probabilità è dato dalla distribuzione di Boltzmann–Gibbs:

$$
p_\theta(\mathbf{x}) = \frac{e^{-E_\theta(\mathbf{x})}}{Z(\theta)},
\qquad
Z(\theta) = \int e^{-E_\theta(\mathbf{x}')}\, d\mathbf{x}',
$$

dove $Z(\theta)$ è la funzione di partizione, cioè l'integrale (o la somma, nel
caso discreto) esteso a *tutto* lo spazio delle configurazioni. La formula è
scritta a temperatura unitaria: a temperatura $T$ l'esponente diventa
$-E_\theta(\mathbf{x})/T$, che per $T$ grande appiattisce la distribuzione e
per $T \to 0$ la concentra sui minimi globali dell'energia. Ogni energia per
cui quell'integrale è finito definisce una densità, e ogni densità strettamente
positiva si può riscrivere come energia,
$E_\theta(\mathbf{x}) = -\log p_\theta(\mathbf{x}) + \text{cost.}$: in linea di
principio le due descrizioni sono equivalenti.

Nel calcolo, però, non lo sono. $Z(\theta)$ si scrive in forma esplicita quando
la struttura del modello lo permette: in una gaussiana; in un modello
autoregressivo o in un flusso, che sono normalizzati per costruzione grazie ai
vincoli sull'architettura imposti dalla verosimiglianza esatta; in una rete
binaria abbastanza piccola da poterne sommare tutti i $2^N$ stati. Per
un'energia scelta senza vincoli sull'architettura e definita su un vettore
$\mathbf{x}$ ad alta dimensione, come un'immagine, la funzione di partizione è
invece intrattabile, e in senso stretto l'espressione «modello a energia»
designa proprio questo caso. Gran parte della letteratura sui modelli a energia
studia ciò che si può fare senza $Z(\theta)$, e muove da un'osservazione
tutt'altro che ovvia: moltissimi compiti non ne hanno mai avuto bisogno.

`````

## Lo stesso oggetto sotto quattro nomi

L'energia ricompare di continuo sotto nomi diversi, e chi la incontra un pezzo
alla volta non la riconosce.

I modelli di diffusione imparano, per ogni livello di rumore, la pendenza di un
paesaggio, che nel {doc}`capitolo sulla diffusione
</ModelliDiffusione/sde-e-ode>` si chiama punteggio (*score*). Generare
significa allora attraversare questa successione di paesaggi, dal più liscio al
più dettagliato.

Le architetture che il {doc}`capitolo sui world model </WorldModels/overview>`
chiama **JEPA** (*Joint-Embedding Predictive Architecture*) sono modelli che,
per prevedere come evolve il mondo, ne confrontano due riassunti invece di
ridisegnarlo pixel per pixel. Sono energie mai trasformate in probabilità:
valutano quanto stiano bene insieme un pezzo di mondo osservato e un pezzo da
predire. Le reti di Hopfield «moderne», a loro volta, richiamano un ricordo con
lo stesso calcolo con cui un Transformer decide a quali parole guardare
{cite}`ramsauer2021hopfield`. LeCun, infine, chiude da anni le sue conferenze
con quattro cose a cui il campo dovrebbe rinunciare, e fra queste c'è il
modello probabilistico, da sostituire con i modelli a energia. L'argomentazione
completa sta nel suo documento programmatico del 2022 {cite}`lecun2022path`.

Diffusione, JEPA, reti di Hopfield moderne e programma di LeCun sembrano
quattro argomenti distinti, ma [hanno in comune un'energia da minimizzare
invece che da normalizzare]{.pt-matita}. Per la diffusione l'affermazione vale
con una riserva, che la {doc}`sezione sulla funzione di partizione
</ModelliEnergia/oltre-la-partizione>` rende precisa. La {doc}`sezione sui
paesaggi di oggi </ModelliEnergia/paesaggi-di-oggi>` riprende i quattro casi
uno per uno.

## Dal paesaggio all'energia

Il percorso comincia da dove l'idea è nata, cioè dalla memoria associativa di
Hopfield {cite}`hopfield1982neural`: una rete di venticinque neuroni che
ricostruisce un ricordo rovinato scendendo in fondo a una valle, con il codice
per vederlo accadere. Segue la macchina di Boltzmann
{cite}`ackley1985learning`, che aggiunge la temperatura e i neuroni nascosti e
trasforma il paesaggio in percentuali. Per dire che una risposta vale il 30%,
però, bisogna aver pesato tutte le altre, cioè aver misurato il paesaggio
intero, e questo è l'ostacolo contro cui urta gran parte dei modelli a energia.

Questo calcolo ha un nome che spaventa più di quanto meriti, ed è la terza
parola presa in prestito dalla fisica: **funzione di partizione**. Qui
«partizione» non ha a che fare con la suddivisione di un insieme in parti né
con le partizioni di un disco fisso: la funzione dà il totale per cui si divide
il peso di ogni configurazione, così che il cento per cento si *ripartisce* fra
tutte quelle possibili. Si indica con la lettera $Z$, iniziale del tedesco
*Zustandssumme*, «somma sugli stati», che è proprio ciò che la funzione
calcola.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello a energia è una carta geografica in rilievo di tutte le risposte
  possibili: ogni risposta ha la sua altezza, bassa se è sensata e alta se è
  assurda. Rispondere significa lasciar rotolare una pallina e guardare in
  quale valle si ferma; imparare significa scavare le valli nei punti giusti.
- Altezze e percentuali dicono la stessa cosa in due lingue, ma tradurre
  dall'una all'altra è faticoso: per dire onestamente «70% gatto» bisogna aver
  pesato tutto quello che un gatto non è. Il confronto fra due risposte non lo
  richiede mai: per sapere quale delle due è più sensata bastano due altezze.
  Pesare tutto il resto del mondo è un calcolo che, su una carta disegnata
  liberamente, nessuno riesce a fare: si chiama funzione di partizione, ed è
  l'ostacolo contro cui urta gran parte dei modelli a energia.
- Il premio Nobel per la fisica del 2024 a Hopfield e Hinton ha ricordato a
  tutti che questo modo di ragionare non è mai stato abbandonato. I generatori
  di immagini a diffusione partono dal rumore e seguono la pendenza di una
  successione di paesaggi, e le reti di Hopfield di oggi richiamano un ricordo
  con lo stesso calcolo con cui i modelli di linguaggio decidono a quali parole
  guardare.
- Le cinque pagine che seguono raccontano la memoria che si ripara da sola, le
  reti che imparano scaldandosi e raffreddandosi, i modi di aggirare il calcolo
  impossibile, il giudizio a coppie («questa risposta sta bene con questa
  domanda?») e i paesaggi che si usano oggi.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un modello a energia assegna un numero a ogni configurazione (basso se la
  configurazione è plausibile, alto altrimenti) e risponde cercando il minimo,
  $\hat{y} = \arg\min_y E_\theta(\mathbf{x}, y)$, senza alcuna probabilità da
  far sommare a uno.
- Energia e probabilità sono legate dalla distribuzione di Boltzmann–Gibbs,
  $p_\theta(\mathbf{x}) = e^{-E_\theta(\mathbf{x})}/Z(\theta)$. Il passaggio
  dall'una all'altra richiede la funzione di partizione $Z(\theta)$, che in
  alta dimensione è intrattabile quando l'energia non ha vincoli
  sull'architettura: è l'ostacolo contro cui urta gran parte dei modelli a
  energia.
- Il premio Nobel per la fisica 2024 a Hopfield e Hinton ha richiamato
  l'attenzione su un filone di ricerca che non si era mai interrotto. Lo
  *score* della diffusione è $-\nabla_{\mathbf{x}} E_t$, una pendenza per ogni
  livello di rumore; la JEPA è un'energia non normalizzata; un passo
  dell'aggiornamento delle reti di Hopfield moderne, con la temperatura scelta
  come nell'attenzione, coincide con la *scaled dot-product attention*, a meno
  della proiezione dei value.
- Le sezioni che seguono trattano la memoria associativa, le macchine di
  Boltzmann e la *contrastive divergence*, i modi di aggirare $Z$, la cornice
  dell’*energy-based learning* e i modelli a energia di oggi.
```
`````

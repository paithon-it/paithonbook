---
titolo_ricerca: "Modelli di diffusione: dal rumore all'immagine"
descrizione: "Come funzionano i modelli di diffusione: il processo che disfa
  un'immagine in rumore, e come si impara a rifarlo per generare immagini
  nuove."
---
# Modelli di Diffusione

```{image} ../figures/aperture/modelli-diffusione.png
:class: pt-apertura only-light
:width: 100%
:alt: Una goccia d'inchiostro cade in un bicchiere d'acqua e si apre in volute.
```

```{image} ../figures/aperture/modelli-diffusione-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una goccia d'inchiostro cade in un bicchiere d'acqua e si apre in volute.
```

Versa una goccia d'inchiostro in un bicchiere d'acqua e osservala. Prima si
forma un filamento scuro, poi delle volute sempre più sottili, e in pochi minuti
tutta l'acqua prende un colore azzurro pallido e uniforme. Succede da solo, ogni
volta, senza che nessuno mescoli. Nessuno ha mai visto, invece, il processo
contrario: l'inchiostro che si ritira spontaneamente dalle volute e torna
a raccogliersi in una goccia. La fisica ha un nome per questa asimmetria, il
secondo principio della termodinamica, e ne trae una conclusione precisa:
disfare è facile; rifare non è *vietato*, ma è così improbabile che non
basterebbe l'età dell'universo per vederlo accadere per caso.

Proprio su questa asimmetria si fonda l'idea dei modelli di diffusione. Nel
2015 Jascha Sohl-Dickstein e colleghi, fra Stanford e Berkeley, pubblicano un
articolo con un titolo che sembra venire da un dipartimento di fisica: *Deep
Unsupervised Learning using Nonequilibrium Thermodynamics*
{cite}`sohl2015deep`. L'ispirazione viene infatti dalla termodinamica di non
equilibrio, e l'idea è di grande eleganza: poiché distruggere un'immagine è
facile e nessuno sa costruirne una da zero, [filmiamo la distruzione e
insegniamo a una rete a proiettare il film al contrario]{.pt-matita}.

Si prende una fotografia e le si aggiunge del rumore, cioè dei numeri estratti
a caso che si sommano ai colori veri e li coprono di puntini. Lo si aggiunge un
poco alla volta, finché dell'immagine non resta che pulviscolo: è il verso
facile, quello della goccia che si disperde. Poi si addestra una rete a
percorrere la pellicola all'indietro, un fotogramma alla volta. Se la rete
impara bene, potrà partire da rumore puro, estratto di nuovo e mai visto prima,
e riavvolgere la pellicola fino a un'immagine che non è mai esistita. Il
risultato non è la fotografia originale: il rumore di partenza è ogni volta
diverso, e da un rumore diverso esce un'immagine diversa.

Nelle formule questi numeri casuali si chiamano sempre «rumore»; nelle
descrizioni a parole li indicano anche pulviscolo e sporco, ma la quantità è la
stessa. Il nome dei modelli di **diffusione** viene dalla goccia d'inchiostro:
il verso facile del processo è quello che la diffonde nell'acqua.

## Il film proiettato al contrario

Un modello di diffusione si basa su due processi, l'uno inverso dell'altro. Il
primo, l’**andata**, non si impara: è una procedura fissa che a ogni passo
attenua un poco la fotografia e le aggiunge una piccola quantità di rumore
casuale. Le operazioni sono due, e la {doc}`sezione su come funziona la
diffusione </ModelliDiffusione/come-funziona>` mostra perché servano entrambe.
Il secondo processo, il **ritorno**, è [l'unica parte che si apprende, e si
riduce a una sola domanda]{.pt-matita}: guardando un fotogramma rumoroso,
*quanto rumore c'è qui sopra?*

Alla rete non si chiede il rumore dell'ultimo passo, ma tutto quello che la
procedura ha aggiunto dalla fotografia pulita fino al livello di rumore $t$,
riscalato in modo che la sua ampiezza non dipenda da $t$. Nelle formule questa
quantità si indica con $\boldsymbol{\epsilon}$. Non coincide con la differenza
fra il fotogramma e l'originale, perché nel frattempo anche la fotografia si è
attenuata: la parte del fotogramma che non viene dalla fotografia è il rumore
richiesto alla rete moltiplicato per un fattore che cresce con $t$.

La risposta della rete ha la forma dell'immagine, con un valore per ogni punto,
ma quei valori descrivono il rumore: è una mappa del rumore, e non un'immagine.
Ricavare un'immagine da questa mappa è meno intuitivo di quanto sembri, e anche
di questo si occupa la sezione su come funziona la diffusione.

`````{tab} Elementare

Prendi una fotografia e rovinala in mille passi. Al passo 10 si nota appena una
grana fine, al passo 500 le forme si riconoscono a fatica, e al passo 1.000 la
foto è diventata rumore puro, come lo schermo di un televisore senza segnale.
Rovinarla è facile, e non richiede intelligenza: basta un
dado. I passi sono mille, e non tre, perché ciascuno sia minuscolo. Nessuno
saprebbe rimettere a posto una foto ridotta a pulviscolo in un colpo solo,
mentre fra due fotogrammi vicini la differenza da recuperare è pochissima.

L'idea decisiva sta nella domanda che si fa alla rete. Non le chiediamo
l'impossibile («da questo pulviscolo ricava una foto»), ma una cosa modesta:
«ecco il fotogramma 500, dimmi quanto sporco c'è qui sopra, punto per punto».
È il lavoro di un restauratore paziente, che non ridipinge il quadro ma sa dire
dove si trova lo sporco e quanto è spesso.

Per allenare la rete servono moltissimi fotogrammi di questo tipo, presi da
ogni foto dell'archivio e da ogni livello di rovina. Nessuno però li prepara
rovinando la foto cinquecento volte di seguito: la quantità di sporco che spetta
al passo 500 si può calcolare in anticipo e stendere in un colpo solo. Per
preparare l'esercizio questo salto va bene: i piccoli passi servono in un altro
momento, quando si genera un'immagine e lo sporco si toglie all'indietro. E
conosciamo sempre la risposta esatta, perché lo sporco l'abbiamo messo noi.

Per generare un'immagine nuova si parte dalla fine. Si estrae a caso del
pulviscolo nuovo, con il dado, come quando si rovinava la foto; questa volta,
però, sotto non c'è nessuna foto. Poi si ripete mille volte il giro di domanda
e risposta, dal passo 1.000 al passo 1. A ogni passo emerge qualcosa (una massa
scura, una sagoma, un gatto), e all'ultimo fotogramma compare un'immagine che
non esisteva da nessuna parte: la rete ha imparato che aspetto ha il mondo.

Verrebbe da pensare che a ogni giro si sollevi un velo di sporco, e che dopo
mille veli il quadro sia pulito. Non succede così: a ogni giro se ne toglie
pochissimo, e sopra se ne getta dell'altro, estratto di nuovo a caso.
L'immagine emerge lo stesso, per due ragioni. La prima è che lo sporco tolto è
mirato, mentre quello aggiunto è casuale. Ogni giro spinge il quadro un poco
più vicino a una figura sensata: mille piccole spinte tutte nella stessa
direzione si sommano, mentre mille spinte date a caso si compensano fra loro.
La seconda ragione richiede i numeri, e la si trova nella {doc}`sezione su come
funziona la diffusione </ModelliDiffusione/come-funziona>`.

`````

`````{tab} Superiore

Il processo diretto, l'andata, è una catena di Markov che corrompe il dato
$\mathbf{x}_0$ in $T$ passi (in DDPM, $T = 1000$):

$$
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\!\left(\mathbf{x}_t;\ \sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\
\beta_t \mathbf{I}\right),
$$

dove $\mathbf{x}_t$ è il dato al passo $t$, $\beta_t$ è una piccola varianza
fissata da uno *schedule* crescente e $\mathbf{I}$ è la matrice identità. A ogni
passo la catena attenua leggermente il segnale e vi aggiunge rumore
gaussiano. La catena ammette inoltre una scorciatoia in forma chiusa:

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

dove $\bar{\alpha}_t = \prod_{s=1}^{t}(1-\beta_s)$, e la sua radice
$\sqrt{\bar{\alpha}_t}$ è la frazione del segnale originale sopravvissuta al
passo $t$. La scorciatoia permette di campionare $\mathbf{x}_t$ direttamente da
$\mathbf{x}_0$, senza percorrere la catena. Per $t \to T$ si ha
$\bar{\alpha}_t \to 0$, e $\mathbf{x}_T$ è rumore puro.

Il risultato su cui si regge l'intero metodo appartiene all'analisi dei
processi di diffusione: se i passi $\beta_t$ sono piccoli, anche il processo
inverso $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ è approssimativamente
gaussiano. È un risultato di decenni anteriore al deep learning: lo pubblica
William Feller nel 1949 {cite}`feller1949theory`, e Sohl-Dickstein e colleghi
lo riprendono come base del loro modello {cite}`sohl2015deep`. L'enunciato
vale nel limite $\beta_t \to 0$ e riguarda soltanto la *forma* del processo
inverso, che è gaussiana come quella dell'andata; la sua media e la sua
covarianza dipendono dalla distribuzione dei dati, che non è nota. È
questa dipendenza che va appresa.

Ha quindi senso modellare il processo inverso, il ritorno, con una gaussiana
parametrizzata da una rete, $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$, con
parametri appresi $\theta$. Il contributo di DDPM {cite}`ho2020denoising` è una
parametrizzazione che riduce l'intero problema a una regressione: la rete
$\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ predice il rumore
$\boldsymbol{\epsilon}$ della scorciatoia in forma chiusa, cioè quello
accumulato da $\mathbf{x}_0$ a $\mathbf{x}_t$, e non l'incremento del solo
passo $t$. La loss da minimizzare è

$$
\mathcal{L} = \mathbb{E}_{\mathbf{x}_0,\, \boldsymbol{\epsilon},\, t}\!\left[\,\big\lVert \boldsymbol{\epsilon}
- \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \big\rVert^2\,\right],
$$

dove il valore atteso è preso su un dato reale $\mathbf{x}_0$, un rumore
$\boldsymbol{\epsilon}$ e un passo $t$ estratti a caso. La loss è un errore
quadratico medio. La derivazione completa, dal limite variazionale fino
a questa forma, è svolta nella sezione su come funziona la diffusione.

`````

## Una parabola in tre atti

In questo campo le idee raramente si affermano al primo tentativo, e questa ha
impiegato sette anni. L'articolo del 2015 dimostra che il meccanismo
funziona (la {numref}`fig-ddpm-passi` ne mostra lo schema), ma su immagini
piccole e con una qualità ancora modesta. Sono gli anni in cui le GAN, nate
l'anno prima, dominano la scena, e la diffusione resta per cinque anni una
curiosità per specialisti.

```{figure} ../figures/ddpm-denoising-iterativo.svg
:name: fig-ddpm-passi
:alt: "Cinque riquadri in fila fra un paesaggio nitido e il rumore puro, etichettati x0, x1, x2, tre puntini di sospensione e xT: il paesaggio si copre di puntini di riquadro in riquadro. La freccia in alto, verso destra, è il processo che aggiunge rumore e non si impara; quella in basso, verso sinistra, è il processo che la rete apprende."
:width: 100%

L'idea di fondo, quella del 2015. I riquadri disegnati sono cinque, ma i tre
puntini stanno per le centinaia di passi che nel foglio non entrano, ed è
proprio questo che la figura vuole mostrare: tanti passi piccoli invece di
pochi grandi. Ogni passo chiede alla rete un compito facile, e la difficoltà si
distribuisce sull'intera catena.
```

La figura mette in evidenza anche un costo. Se la generazione è una catena di
centinaia di passi e ogni passo richiede una risposta della rete, per produrre
un'immagine bisogna interrogare la rete centinaia di volte, e non una sola.
Passare alla rete un fotogramma rumoroso insieme al suo livello di rumore e
leggerne la risposta si chiama **una valutazione della rete**, e il numero di
valutazioni (in inglese NFE, *number of function evaluations*) misura il costo
di una generazione.

Il secondo atto si svolge nel 2020. Jonathan Ho, Ajay Jain e Pieter Abbeel, a
Berkeley, semplificano la formulazione e le danno il nome di **DDPM**,
*Denoising Diffusion Probabilistic Models* {cite}`ho2020denoising`.
L'addestramento si riduce a «indovina il rumore», e la rete che deve
indovinarlo viene dalla visione artificiale: si chiama U-Net, e la sezione su
come funziona la diffusione la descrive per esteso. Per la prima volta le
immagini prodotte reggono il confronto con quelle delle migliori GAN, e il
giudizio non si basa sull'occhio ma su una misura, il FID (*Fréchet Inception
Distance*, definito nel capitolo sulle GAN). Il FID mette a paragone l'insieme
delle immagini generate con quello delle immagini vere e dice quanto i due si
somigliano: più è basso, migliore è il risultato.

Il terzo atto arriva un anno dopo, con un articolo il cui titolo riassume il
risultato: *Diffusion Models Beat GANs on Image Synthesis*
{cite}`dhariwal2021diffusion`. [La diffusione supera le migliori GAN nel FID,
che tiene conto insieme della qualità e della varietà, e si distingue
soprattutto per la varietà delle immagini che sa produrre]{.pt-matita}. Una
GAN, infatti, può fissarsi su pochi soggetti e ripetere sempre quelli: è il
difetto che il {doc}`capitolo sulle GAN </GAN/overview>` descrive in dettaglio.

L'epilogo, il 2022, appartiene ormai alla cronaca oltre che alla ricerca. Nel
giro di pochi mesi OpenAI presenta DALL·E 2 (aprile), Google risponde con
Imagen (maggio, annunciato ma non accessibile al pubblico), Midjourney apre la
beta a tutti (luglio) e soprattutto, in agosto, arriva Stable Diffusion. Il
modello nasce dai *latent diffusion models* del gruppo di Björn Ommer a Monaco
di Baviera {cite}`rombach2022high`, che diffondono non l'immagine ma una sua
versione compressa. Stable Diffusion viene rilasciato con i pesi aperti.

I pesi sono i milioni di numeri che una rete contiene dopo l'addestramento, cioè
tutto quello che ha imparato. Rilasciarli vuol dire pubblicare un file che
chiunque può scaricare e usare a casa propria. Per la prima volta si può
scrivere «un gatto nero che salta sul muro, in stile acquerello» e veder
comparire l'immagine sul proprio computer, e non nel data center di qualcun
altro. La generazione di immagini smette di essere una dimostrazione da
laboratorio e diventa un fenomeno pubblico, con il suo seguito di entusiasmo,
di cause legali sui dati di addestramento e di domande aperte sul lavoro
creativo.

## Il falsario e il restauratore

```{figure} ../figures/modelli-diffusione.svg
:name: fig-dal-rumore-all-immagine
:alt: "Quattro riquadri in fila, da rumore puro a immagine nitida. La freccia in alto, verso destra, marca il processo di generazione che toglie rumore un passo alla volta; la freccia in basso, verso sinistra, marca il processo di corruzione che lo aggiunge e che non si impara."
:width: 100%

Le due frecce del capitolo, lette questa volta nel verso della generazione. I
riquadri vanno dal rumore all'immagine nitida, e in alto sta la freccia che
toglie il rumore, l'unica per cui serve una rete addestrata. La freccia in
basso, che il rumore lo aggiunge, è una procedura fissa e si può calcolare.
```

L'asimmetria della {numref}`fig-dal-rumore-all-immagine` è la ragione per cui
il metodo funziona. Poiché l’andata è nota, [da ogni singola fotografia si
possono ricavare senza alcuno sforzo tutti gli esempi di addestramento che si
vogliono]{.pt-matita}. Si sceglie uno dei mille livelli di rumore, si campiona
il rumore e lo si aggiunge alla fotografia: si ottiene così una domanda
(«quanto rumore c'è qui sopra?») di cui si conosce già la risposta. Il rumore
campionato è ogni volta diverso, quindi la stessa fotografia allo stesso
livello non produce mai due volte lo stesso esercizio. Il ritorno diventa
allora un problema come quelli del
{doc}`capitolo sul machine learning </MachineLearning/overview>`: una serie di
domande accompagnate dalla risposta giusta, tante quante ne servono.

Il capitolo sulle GAN si è chiuso, nella {doc}`sezione sulle loro evoluzioni
</GAN/applicazioni-evoluzioni>`, raccontando il passaggio di testimone del 2021
dal lato di chi lo cede, con i due difetti del duello. Visto dal
lato di chi lo riceve, lo stesso passaggio ha un meccanismo preciso, e anche un
costo.

`````{tab} Elementare

Una GAN è un duello fra un falsario e un esperto d'arte, che si allenano
ostacolandosi a vicenda. Quando funziona i risultati sono spettacolari, ma
tenere in equilibrio due avversari è difficile: se uno dei due prende il
sopravvento l'allenamento si inceppa. Il falsario può anche scoprire un solo
quadro che inganna sempre l'esperto, e da quel momento dipingere soltanto
quello: è il *mode collapse* del capitolo sulle GAN, la fine della varietà.

Il modello di diffusione è invece un restauratore solitario con un compito
modesto: guardare il quadro sporco e dire dove si trova lo sporco, mille volte.
Non ci sono avversari né equilibri delicati da mantenere: imparare è come
studiare su un libro di esercizi con le soluzioni in fondo, perché la risposta
giusta la conosciamo sempre. E siccome deve saper rispondere su *ogni* foto
dell'archivio, il restauratore non può rifugiarsi in un unico quadro vincente.
La varietà nasce così dal compito stesso. Quando si perde, è per altre cause:
ad esempio la manopola che decide quanto il disegno debba obbedire a una
richiesta scritta, se la si gira troppo.

Lo svantaggio è la lentezza. Il falsario, una volta allenato, dipinge in una
pennellata sola: a una domanda alla rete corrisponde un'immagine. Il
restauratore, invece, per una sola immagine deve ripetere il suo giro di
domanda e risposta centinaia o migliaia di volte. La stabilità comporta
un'attesa più lunga, e accorciare quell'attesa è diventato un filone di ricerca
a sé.

`````

`````{tab} Superiore

Confrontiamo i due metodi sotto tre aspetti.

**Stabilità.** L'addestramento di una GAN cerca l'equilibrio di un gioco
minimax $\min_G \max_D V(D,G)$: una dinamica a due giocatori che può oscillare,
divergere o collassare, come mostra il capitolo sulle GAN. La diffusione
minimizza invece una singola loss di regressione, $\mathcal{L} =
\mathbb{E}\lVert\boldsymbol{\epsilon} -
\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\rVert^2$. Si tratta di un
obiettivo stazionario, che si minimizza con la discesa del gradiente come in
qualunque problema supervisionato, senza equilibri da inseguire.

**Diversità.** Il minimo della loss quadratica si raggiunge nella media
condizionata $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, come si
dimostra nella {doc}`sezione sulla loss </RetiNeurali/da-dove-viene-la-loss>`.
Questa media è definita per *ogni* immagine rumorosa $\mathbf{x}_t$ e a *ogni*
livello di rumore, quindi il bersaglio dell'addestramento è l'intera
distribuzione, mode comprese. Il *mode collapse* nasce dalla struttura del
gioco avversario, in cui il generatore è premiato se inganna $D$, e può
riuscirci anche con una sola moda. Nella regressione sul rumore non c'è un
avversario da ingannare, e una moda trascurata resta un errore che la loss
penalizza in proporzione alla sua massa.

L'argomento vale per il minimo, che una rete finita approssima, e la varietà si
può perdere per altre vie: la guida forte, trattata nella {doc}`sezione sulla
guida </ModelliDiffusione/guida>`, e la memorizzazione di singoli esempi di
addestramento {cite}`carlini2023extracting`. Sul piano sperimentale, Dhariwal
e Nichol {cite}`dhariwal2021diffusion` misurano, oltre alla qualità, anche la
copertura della distribuzione dei dati, attraverso il richiamo (*recall*).
L'argomento, infine, non dipende dal limite variazionale, perché la loss usata
in pratica ne è una versione ripesata, e non il limite stesso, come mostra la
{doc}`sezione su come
funziona la diffusione </ModelliDiffusione/come-funziona>`.

**Costo di campionamento.** Una GAN genera un campione con una sola valutazione
della rete, mentre un DDPM ne richiede $T$ (mille, nella formulazione
originale), perché il campionamento percorre l'intera catena inversa. Questo è
lo svantaggio del metodo, e ha aperto un filone di ricerca sui campionatori
accelerati, a partire da DDIM, che riduce i passi a poche decine. A questi
campionatori è dedicata la {doc}`sezione sui campionatori veloci
</ModelliDiffusione/campionatori-veloci>`.

`````

Non c'è dunque un vincitore assoluto, ma un compromesso fra due meccanismi.
Una GAN genera con una sola valutazione della rete e un DDPM con molte: la
diffusione guadagna in stabilità dell'addestramento e in copertura della
varietà, ma richiede più tempo per generare.

Buona parte del lavoro successivo sulla diffusione è servita a ridurre questo
costo, e alcuni di quei metodi, per riuscirci, hanno reintrodotto un
discriminatore, che è il nome tecnico dell'esperto d'arte del capitolo sulle
GAN. Il duello, invece di sparire, è rientrato come strumento ausiliario dentro
un sistema che di per sé non ne ha bisogno. Dal 2022 in poi, però, i generatori
di immagini arrivati al pubblico hanno l'impianto della diffusione, e non
quello delle GAN: è questo impianto che il capitolo analizza pezzo per pezzo.

## Dal rumore all'immagine

In questo capitolo le tappe principali sono tre. La prima è la meccanica di
base: i due processi di DDPM {cite}`ho2020denoising` visti da vicino, la loss
con cui si misura l'errore della rete, la sua architettura (una vecchia
conoscenza della visione artificiale) e infine tutto il meccanismo in
miniatura, funzionante, in poche righe di Python. La seconda tappa è il salto
di scala: la rete lavora non sulla fotografia ma su una sua versione compressa
decine di volte, ed è per questo che Stable Diffusion {cite}`rombach2022high`
funziona su un computer di casa. Alla stessa tappa appartiene il modo di
indicare al modello, a parole, che cosa disegnare.

La terza tappa è l'incontro con i Transformer {cite}`vaswani2017attention`,
quelli del capitolo che porta il loro nome. La domanda è se si possa eliminare
la rete di visione e mettere al suo posto un Transformer
{cite}`peebles2023scalable`. La risposta è sì, e ha cambiato il modo in cui
questi modelli si costruiscono. Ha anche aperto una possibilità che non ci si
aspettava: lo stesso procedimento, applicato a blocchi di fotogrammi invece che
a singole fotografie, produce video, ed è da qui che nascono i filmati
generati a partire da una frase.

Intorno a queste tre tappe si dispongono le sezioni che le sostengono e ne
traggono le conseguenze. Prima del salto di scala vengono il limite continuo e
il flow matching. Il limite continuo trasforma i mille passi in una sola
equazione differenziale, cioè in una regola che dice come l'immagine cambia
istante per istante; il flow matching sceglie il percorso invece di ereditarlo
dal modo in cui si è deciso di aggiungere rumore alle immagini. Dopo i
Transformer vengono i campionatori, cioè le procedure che percorrono il
ritorno: quelli veloci riducono i passi a qualche decina, e certi generatori
arrivano a un passo solo. Seguono la guida, con cui si decide quanto il
risultato debba obbedire alla richiesta, e infine lo stesso procedimento
applicato a uno stato fatto di simboli invece che di numeri, cioè al testo.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello di diffusione impara a proiettare al contrario il film di una foto
  che si rovina. L'andata (aggiungere un pizzico di rumore mille volte, finché
  non resta che pulviscolo) è una procedura fissa: per eseguirla basta un dado.
  Il ritorno è l'unica cosa che si apprende, e si riduce a una sola domanda,
  «quanto rumore c'è qui sopra?»: il rumore da misurare è tutto quello
  accumulato dalla foto pulita in poi, e non il pizzico dell'ultimo passo.
  L'idea viene da un'osservazione della fisica: disfare è facile, mentre
  rifare per caso è così improbabile da non accadere mai.
- DDPM rende l'addestramento facile perché alla rete non chiede un capolavoro,
  ma una cosa modesta: «dimmi quanto rumore ho steso su questa foto».
  Conosciamo sempre la risposta esatta, perché il rumore l'abbiamo messo
  noi: è come studiare su un libro di esercizi con le soluzioni in fondo.
- Nel 2021 un lavoro di riferimento mostra, con le misure, che la diffusione
  supera le migliori GAN nella qualità e nella varietà dei risultati. Nel 2022,
  con DALL·E 2, Imagen, Midjourney e soprattutto Stable Diffusion, che chiunque
  può scaricare, la diffusione diventa un fenomeno di massa.
- Rispetto alle GAN non c'è un duello fra falsario ed esperto, quindi
  l'allenamento non si inceppa. La varietà, se si perde, si perde per altre
  cause, come una guida troppo forte (la manopola che decide quanto il disegno
  obbedisca alla richiesta), e non perché il modello si rifugi in un unico
  quadro vincente.
  Lo svantaggio è l'attesa: il falsario dipinge in una pennellata sola, mentre
  il restauratore ripete il suo giro centinaia di volte. Fra i due metodi c'è
  un compromesso, non una classifica: più tempo, in cambio di stabilità e
  varietà.

```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un modello di diffusione impara a invertire una degradazione. L'andata
  (aggiungere rumore in molti piccoli passi) è fissa e semplice da calcolare;
  il ritorno è l'unica parte che si apprende, e ciò che la rete impara è
  stimare il rumore presente: a toglierlo provvede poi la procedura di
  campionamento. L'idea nasce dalla termodinamica di non equilibrio
  {cite}`sohl2015deep`, mentre il risultato che la sostiene (per passi piccoli
  il processo inverso è approssimativamente gaussiano) è di Feller
  {cite}`feller1949theory`.
- DDPM {cite}`ho2020denoising` riduce l'addestramento a una regressione, la
  predizione del rumore iniettato, con loss
  $\mathbb{E}\lVert\boldsymbol{\epsilon} -
  \boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\rVert^2$, e lo rende stabile
  come quello di un problema supervisionato.
- Nel 2021 la diffusione supera le GAN nel FID e nella copertura delle mode
  {cite}`dhariwal2021diffusion`. Nel 2022, con DALL·E 2, Imagen, Midjourney e
  Stable Diffusion, rilasciato con i pesi aperti {cite}`rombach2022high`,
  diventa un fenomeno pubblico.
- Rispetto alle GAN non c'è un gioco avversario, né il *mode collapse*
  che ne deriva (la varietà, se si perde, si perde per la guida forte
  o per la memorizzazione); l'addestramento è stabile, ma il campionamento
  richiede molte valutazioni della rete invece di una.

```

`````

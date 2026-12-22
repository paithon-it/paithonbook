---
titolo_ricerca: "World model di Ha e Schmidhuber: imparare sognando"
descrizione: "L'esperimento del 2018 con V, M e C: un agente che si allena nel
  sogno di un modello, la linea Dreamer e i tre moduli scritti in PyTorch."
---
# Mondi in miniatura: imparare sognando

L'esperimento del 2018 sembra uscito da un racconto più che da un laboratorio
di machine learning. David Ha e Jürgen Schmidhuber prendono un livello di
*Doom* (lo storico sparatutto) in cui bisogna schivare palle di fuoco, e su
quel livello addestrano un agente che, per tutta la durata dell'addestramento,
non entra mai nel gioco vero.

Il procedimento comincia con la raccolta di migliaia di partite giocate
premendo i tasti a caso. A partire da quelle partite, due reti neurali
costruiscono una copia del gioco, compressa e approssimativa. Infine l'agente
si allena esclusivamente dentro quella copia, che gli autori chiamano il suo
«sogno». Quando viene riportato nel gioco autentico, l'agente schiva le palle
di fuoco abbastanza a lungo da superare largamente la soglia oltre la quale il
livello si considera «risolto» {cite}`ha2018world`.

L'articolo ha un titolo di due parole, *World Models*, e a NeurIPS 2018 è
stato presentato come *Recurrent World Models Facilitate Policy Evolution*.
Contiene anche un secondo esperimento, su un gioco di guida, nel quale il
sogno non ha alcun ruolo. È l'esperimento in cui si osserva più facilmente il
funzionamento dei singoli moduli, e per questo lo esaminiamo per primo.

In entrambi gli esperimenti il world model è una copia interna dell'ambiente,
compressa e appresa dai dati: dentro questa copia provare un'azione ha un
costo basso, e un errore non ha conseguenze. Dallo schema di Ha e Schmidhuber
si passerà poi ai lavori che ne sono derivati, fino agli agenti Dreamer e ai
diamanti di *Minecraft*, e infine ai tre moduli scritti in PyTorch.

## Tre lettere per un pilota: V, M e C

Lo schema ha tre componenti, ciascuno indicato con una lettera sola: **V** come
*visione*, **M** come *memoria*, **C** come *controller*. V comprime ogni
fotogramma in un piccolo codice, cioè in una breve lista di numeri.

M impara come quel codice cambia in risposta alle azioni. È una rete
ricorrente (in sigla RNN), cioè una rete che legge i dati un passo alla volta e
conserva un riassunto di tutto ciò che ha già visto; quel riassunto si indica
con $\mathbf{h}$. Ha e Schmidhuber usano la variante chiamata LSTM, capace di
conservare un'informazione per molti passi invece di lasciarla svanire.
Infine C, di gran lunga il più piccolo dei tre componenti, legge il codice e
la memoria e sceglie l'azione.

Le dimensioni di V, M e C che seguono si riferiscono al gioco di guida,
*CarRacing-v0*: una pista vista dall'alto, generata a caso a ogni partita,
sulla quale il pilota C si allena nel gioco vero. Secondo gli autori, su questo
gioco lo schema è il primo sistema in grado di *risolvere* il compito: ottiene
906 punti di media su 100 piste, contro una soglia di 900. La soglia è fornita
insieme all'ambiente e la usano tutti, così che i risultati si possano
confrontare.

La parola «risolto», accanto a un numero, significa soltanto «sopra la soglia
fissata dall'ambiente»: per questo il numero va letto insieme alla soglia e al
modo in cui la si misura. Il sogno, invece, entra soltanto nell'esperimento
sullo sparatutto, dove i moduli hanno dimensioni diverse: chi ne cita i
risultati deve citare anche quelle dimensioni.

La {numref}`fig-world-model-vmc` mostra il ciclo completo, con $\mathbf{h}$ e
la LSTM indicati al loro posto: l'azione scelta da C torna all'ambiente, che
produce il fotogramma successivo. La figura mostra anche l'anello tratteggiato
che distingue questa architettura: [M può alimentare se stesso, sostituendosi
all'ambiente]{.pt-matita}, e quell'anello è il circuito del sogno.

```{figure} ../figures/world-model-vmc.svg
:name: fig-world-model-vmc
:alt: "Pipeline del world model: l'ambiente produce un fotogramma che V, l'autoencoder variazionale, comprime in un codice z di 32 numeri; M, una rete ricorrente LSTM, predice la distribuzione del prossimo codice; C, un controller lineare da 867 parametri, legge z e h e sceglie l'azione. L'azione torna all'ambiente e, per una diramazione, rientra anche in M, che senza di essa predirebbe lo stesso futuro qualunque cosa l'agente faccia. Un anello tratteggiato sopra M indica il sogno, in cui la predizione di M rientra come suo input al posto dell'ambiente."
:width: 100%

I tre moduli di Ha e Schmidhuber: nel gioco vero il ciclo passa
dall'ambiente; nel sogno l'anello tratteggiato lo sostituisce. L'azione fa due
strade: torna all'ambiente e rientra in M, e quella diramazione rende il
modello utile per decidere.
```

### V come Visione: il mondo in trentadue numeri

Un fotogramma di *CarRacing*, ridotto a $64 \times 64$ pixel, contiene 4.096
pixel. Ogni pixel però è colorato, e per descrivere un colore servono tre
numeri (quanto rosso, quanto verde e quanto blu): il fotogramma è quindi fatto
di $64 \times 64 \times 3 = 12\,288$ numeri. Sono troppi, e quasi tutti
ridondanti, perché [alla guida non servono i singoli fili d'erba, serve sapere
dove curva la strada e dove sta l'auto]{.pt-matita}.

V è un encoder addestrato a comprimere ogni fotogramma in un codice di 32
numeri: rispetto ai 12.288 di partenza, una riduzione di 384 volte. Il suo nome
tecnico è autoencoder variazionale, in sigla VAE: è il modello che la
{doc}`sezione sull'ELBO e la riparametrizzazione
</ModelliLatenti/il-salto-probabilistico>` ricava passo per passo
{cite}`kingma2014auto`. Il codice è il vettore $\mathbf{z} \in \mathbb{R}^{32}$,
che riassume ciò che si vede in quell'istante. V ha circa 4,3 milioni di
parametri, una cifra che comprende anche il decoder necessario ad
addestrarlo, ed è di gran lunga il più grande dei tre moduli.

`````{tab} Elementare

Descrivi la schermata di gioco a un amico al telefono. Non gli detti i 4.096
puntini uno per uno, ciascuno con i suoi tre numeri di colore: gli dici «curva
a sinistra, auto al centro, erba sui bordi», cioè poche informazioni, ma
quelle giuste. Il VAE fa la stessa cosa, con una differenza: nessuno gli ha
indicato *quali* informazioni tenere, e le ha scelte da solo. Ci riesce perché
il suo addestramento è un esercizio di andata e ritorno: comprime il
fotogramma in 32 numeri, poi prova a ridisegnarlo partendo dal solo riassunto.

Se il disegno somiglia all'originale, il riassunto conteneva l'essenziale; se
non gli somiglia, quei 32 numeri vanno usati meglio. Al telefono succede lo
stesso: se dalla tua descrizione l'amico disegna una scena quasi uguale a
quella che vedi, la descrizione era buona.

L'esercizio ha però una seconda regola. Chi guarda lo schermo non detta una
frase precisa, ma una frase con il suo margine di incertezza («più o meno curva
a sinistra»), e ogni volta ne sceglie a caso una un po’ diversa dentro quel
margine. La stessa schermata una volta diventa «curva a sinistra», un'altra
volta «piega a sinistra», e l'amico deve saper disegnare una scena sensata in
tutti e due i casi.

Il voto che riceve chi riassume, poi, non dipende soltanto dalla somiglianza
del disegno: una sua parte penalizza chi restringe il margine fino a ridurlo a
una frase sola, e chi si allontana dal modo di parlare comune a tutti. Senza
questa penalità, chi riassume imparerebbe a dettare sempre la stessa frase
precisa, e l'amico imparerebbe a disegnare soltanto quella.

Tutta questa cura serve perché nel sogno le frasi non verranno più dettate da
chi guarda lo schermo. Le inventerà M, che non vede mai lo schermo, e le sue
frasi non coincideranno mai parola per parola con quelle vere. Se l'amico
sapesse disegnare soltanto le poche frasi imparate a memoria, davanti a una
frase inventata poserebbe la matita, e il sogno si interromperebbe lì.

`````

`````{tab} Superiore

Consideriamo l'encoder del VAE, che associa al fotogramma $\mathbf{x} \in
\mathbb{R}^{64 \times 64 \times 3}$ una distribuzione gaussiana sullo spazio
latente:

$$
q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}\!\big(\mathbf{z};\, \boldsymbol{\mu}_\phi(\mathbf{x}),\,
\mathrm{diag}(\boldsymbol{\sigma}_\phi^2(\mathbf{x}))\big),
\qquad
\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon},
\quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

dove $\boldsymbol{\mu}_\phi(\mathbf{x})$ e
$\boldsymbol{\sigma}_\phi(\mathbf{x})$ sono la media e la deviazione standard
prodotte da una pila di convoluzioni con parametri $\phi$, e $\mathbf{z} \in
\mathbb{R}^{32}$ è il codice latente. La seconda uguaglianza è il *trucco
della riparametrizzazione*, che scrive il campione come funzione
deterministica dei parametri e di un rumore indipendente: in questo modo il
passaggio resta campionabile e diventa derivabile. L'addestramento massimizza
l'ELBO,

$$
\mathcal{E}_{\theta,\phi}(\mathbf{x}) =
\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\big[\ln p_\theta(\mathbf{x} \mid \mathbf{z})\big]
\;-\; D_{\mathrm{KL}}\big[q_\phi(\mathbf{z} \mid \mathbf{x}) \,\big\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big],
$$

dove $p_\theta$ è il decoder con parametri $\theta$. Con un decoder gaussiano a
varianza fissa $\sigma_x^2$ il primo termine vale, a meno di una costante,
$-\lVert \mathbf{x} - \hat{\mathbf{x}} \rVert^2 / (2\sigma_x^2)$, dove
$\hat{\mathbf{x}}$ è la ricostruzione. È la forma usata nell'articolo, che
chiama questo termine distanza $L_2$ fra l'immagine e la sua ricostruzione, e
nel codice pubblicato ne calcola il quadrato. Il secondo termine mantiene ogni
$q_\phi(\mathbf{z} \mid \mathbf{x})$ vicina alla prior, cioè impedisce alle
varianze di ridursi a zero e alle medie di allontanarsi. La derivazione
completa si trova nella sezione sull'ELBO. La stessa forma, una verosimiglianza
meno un termine KL, ritorna nella loss del modello di Dreamer.

```{figure} ../figures/vae-autoencoder-che-immaginano.svg
:name: fig-latente-campionabile
:alt: "Lo spazio latente di un VAE disegnato come un insieme di nuvole gaussiane parzialmente sovrapposte, una per ciascun esempio codificato. Un punto viene campionato in una zona intermedia, che non corrisponde a nessun esempio visto, e il decoder lo trasforma comunque in un'immagine plausibile."
:width: 92%

Perché le nuvole si sovrappongono. Codificando ogni fotogramma in una
distribuzione invece che in un punto, lo spazio resta pieno: anche i punti
mai visti decodificano in qualcosa di sensato.
```

La proprietà mostrata in {numref}`fig-latente-campionabile` è ciò che rende V
utilizzabile da M. Se lo spazio latente avesse dei buchi, la ricorrenza che
genera il codice successivo arriverebbe presto in una regione che nessun
fotogramma vero ha mai occupato; lì la dinamica di M non è stata stimata su
alcun dato, e il sogno si interromperebbe dopo pochi passi.

Nell'articolo V viene addestrato *per primo*, in modo non supervisionato, su
fotogrammi raccolti da una policy casuale; il decoder serve solo durante
l'addestramento. Su *CarRacing* V ha circa 4,3 milioni di parametri.

`````

### M come Memoria: la fisica del gioco in una RNN

[Un fotogramma compresso è una fotografia e non un film, quindi non dice che
cosa succederà]{.pt-matita}. Il secondo modulo impara la **dinamica** del
gioco, cioè risponde a questa domanda: dati il codice dell'istante attuale,
l'azione scelta e la memoria di ciò che è successo prima, quale sarà il codice
all'istante successivo?

M è una LSTM, la rete ricorrente con i *gate* (i cancelli che decidono che cosa
ricordare e che cosa dimenticare) incontrata nella {doc}`sezione sui modelli
di sequenza </NaturalLanguageProcessing/modelli-sequenza>`
{cite}`hochreiter1997long`. Qui però la «frase» da proseguire non è fatta di
parole ma di codici $\mathbf{z}$. M lavora sui soli 32 numeri del codice,
senza mai elaborare i pixel, ed è per questo veloce e poco costoso da
eseguire.

Il riassunto che M conserva da un passo all'altro è un vettore di 256 numeri,
la $\mathbf{h}$ della figura. In realtà una LSTM conserva due riassunti; il
secondo, lo stato di *cella*, nello sparatutto viene letto anche dal
controller. In tutto a M bastano poco più di 400.000
parametri, meno di un decimo di quelli di V.

`````{tab} Elementare

Un’amica ha giocato mille partite. Le descrivi la situazione in una frase
(«sono a metà curva, sto accelerando») e lei ti dice come prosegue: «esci
largo verso l'erba». Non ha bisogno di *vedere* lo schermo: le basta il
riassunto, perché conosce bene la fisica del gioco. La domanda che le fai
non è mai «come va a finire?», ma «come va a finire *se accelero*?», e se
le chiedi «e se freno?» ti risponde un'altra cosa. Senza l'azione nella
domanda, la sua risposta sarebbe la stessa qualunque cosa tu faccia, e non ti
aiuterebbe a decidere niente.

Un'amica onesta, poi, non risponde con una certezza ma con un ventaglio di
possibilità: «quasi sempre esci largo; ogni tanto tieni la curva». M è
costruito allo stesso modo: per ogni situazione prevede le diverse
continuazioni possibili, ciascuna con la sua probabilità, come le previsioni
del tempo che dicono «pioggia al 70%» invece di garantire il sole.

M non sceglie nemmeno fra due o tre finali già pronti. La descrizione è fatta
di trentadue numeri, e per ciascuno di essi, preso singolarmente, M apre un
ventaglio di cinque alternative. Scegliendo un'alternativa per ogni numero, i
finali possibili sono cinque moltiplicato per sé stesso trentadue volte, cioè
più di ventimila miliardi di miliardi. In generale il futuro di un gioco, come
quello del mondo, non è mai scritto del tutto, e un modello che lo presentasse
come certo direbbe il falso.

`````

`````{tab} Superiore

M è una **MDN-RNN**: una LSTM (256 unità nascoste su *CarRacing*) la cui testa
di uscita è una *mixture density network*, l'architettura proposta da
Christopher Bishop nel 1994 per far predire a una rete un'intera
distribuzione anziché un singolo valore. La ricorrenza, scritta per esteso,
mostra in quale punto entra l'azione:

$$
\mathbf{h}_{t+1} = \mathrm{LSTM}\big(\mathbf{h}_t,\, [\mathbf{z}_t ; \mathbf{a}_t]\big),
$$

$$
P(\mathbf{z}_{t+1} \mid \mathbf{z}_t, \mathbf{a}_t, \mathbf{h}_t)
= \prod_{i=1}^{32} \sum_{k=1}^{K} \pi_{k,i}(\mathbf{h}_{t+1})\,
\mathcal{N}\!\big(z_{t+1,i};\, \mu_{k,i}(\mathbf{h}_{t+1}),\,
\sigma_{k,i}^2(\mathbf{h}_{t+1})\big),
$$

dove $\mathbf{h}_t$ è lo stato nascosto della LSTM *prima* del passo $t$, cioè
il riassunto di tutto ciò che è successo fino a $t-1$ compreso; $[\mathbf{z}_t
; \mathbf{a}_t]$ è la concatenazione del codice corrente e dell'azione scelta
($\mathbf{a}_t \in \mathbb{R}^3$ nel gioco di guida: sterzo, acceleratore,
freno); $\mathbf{h}_{t+1}$ è il nuovo stato nascosto, funzione deterministica
dei tre argomenti che compaiono a destra della barra verticale.

Poiché i parametri della miscela dipendono solo da $\mathbf{h}_{t+1}$,
l'azione influisce sulla predizione solo attraverso la ricorrenza: se non vi
entrasse, M predirebbe lo stesso futuro qualunque cosa l'agente facesse, e
perderebbe la sua funzione, che è prevedere le conseguenze di una scelta. La
convenzione sui pedici è la stessa del controller, che sceglie $\mathbf{a}_t$
leggendo $\mathbf{z}_t$ e $\mathbf{h}_t$: lo stato $\mathbf{h}_t$ esiste
*prima* che l'azione venga decisa. Nello scheletro in PyTorch è la riga
`nn.LSTM(dim_z + dim_a, dim_h)` a realizzare questa ricorrenza.

Restano gli altri simboli. $z_{t+1,i}$ è la $i$-esima delle 32 componenti del
prossimo codice, e ciascuna ha la *propria* miscela di $K = 5$ gaussiane, con
pesi $\pi_{k,i}$ (prodotti da una softmax, con somma 1) e con $\mu_{k,i}$ e
$\sigma_{k,i}$ che ne danno il centro e l'incertezza. La fattorizzazione nel
prodotto afferma che la scelta della gaussiana è indipendente da una dimensione
all'altra. Di conseguenza il modello non pesa cinque «versioni del futuro» già
confezionate, ma ne può comporre $5^{32}$, combinando le alternative di ogni
dimensione. La fattorizzazione è però anche una rinuncia, che gli autori
dichiarano: fra le componenti del prossimo codice, una volta fissato lo stato
$\mathbf{h}_{t+1}$, non è modellata alcuna correlazione, quindi le trentadue
scelte possono essere incoerenti fra loro.

L'addestramento minimizza la log-verosimiglianza negativa dei codici osservati
nelle partite raccolte,

$$
\mathcal{L}_M = -\sum_{t} \sum_{i=1}^{32} \ln \sum_{k=1}^{K}
\pi_{k,i}(\mathbf{h}_{t+1})\,
\mathcal{N}\!\big(z_{t+1,i};\, \mu_{k,i}(\mathbf{h}_{t+1}),\,
\sigma_{k,i}^2(\mathbf{h}_{t+1})\big),
$$

con il *teacher forcing*: a ogni passo l'ingresso $\mathbf{z}_t$ è il codice
della partita registrata, e non la predizione di M. Più precisamente, quel
codice non è la media dell'encoder ma un campione estratto di nuovo da
$q_\phi(\mathbf{z} \mid \mathbf{x}_t)$ a ogni batch, così che M non si adatti
a una sola realizzazione del codice.

Su *Doom* M predice anche la probabilità che l'episodio finisca perché
l'agente muore, e nel sogno la partita termina quando questa probabilità
supera il 50%. Su *CarRacing* M ha in tutto poco più di 400.000 parametri. La
temperatura del sogno, il parametro che regola quanto sia variabile il «mondo
interno», agisce proprio sulla miscela.

`````

### C come Controller: il pilota minimalista

Dopo un encoder con milioni di parametri e una memoria con centinaia di
migliaia, il modulo che *decide* è il più piccolo dei tre. C concatena i 32
numeri del codice visivo e i 256 della memoria, 288 in tutto, e vi applica una
trasformazione affine: per ciascuno dei tre comandi (sterzo, acceleratore,
freno) calcola una somma pesata dei 288 numeri più una costante, per un totale
di $288 \times 3 + 3 = 867$ parametri. Qui sta la tesi dell'articolo: [se V e M
hanno estratto la struttura utile del mondo, per agire basta una policy
lineare]{.pt-matita}.

Gli autori misurano quanto contino il codice e la memoria togliendo o cambiando
un componente alla volta, sempre su *CarRacing*, con un procedimento detto
*ablazione*. Ogni risultato è la media del punteggio su cento piste, e il
numero dopo il ± è la deviazione standard, cioè una misura di quanto il
punteggio cambia da una pista all'altra.

Un C lineare che legge il solo codice visivo ottiene $632 \pm 251$. Se gli si
dà più capacità, aggiungendo uno strato nascosto fra ingresso e uscita, sale a
$788 \pm 141$. Se invece lo si lascia lineare e gli si fornisce la memoria di
M, arriva a $906 \pm 21$. In sintesi, aumentare la capacità del controller
migliora il punteggio, ma il contributo della memoria di M è molto maggiore, e
rende anche il pilota più regolare da una pista all'altra.

`````{tab} Elementare

Al banco di un fonico c’è una fila di manopole: ciascuna alza o abbassa il
volume con cui un ingresso arriva a una delle uscite, e le uscite sono soltanto
tre. In questo caso gli ingressi sono i 288 numeri che descrivono la situazione
(che cosa si vede adesso e che cosa si ricorda di prima), ogni manopola
stabilisce quanto conta uno di quei numeri per una delle uscite, e le tre
uscite sono i comandi: sterzo, acceleratore e freno. Per C, imparare a guidare
significa trovare la posizione giusta di 867 manopole: sono pochissime, se si
pensa che una sola immagine del gioco è fatta di 12.288 numeri.

Su questo si regge l'esperimento: V e M hanno già svolto la parte difficile,
cioè capire come funziona il mondo, e a chi guida resta un lavoro da
riflesso.

Di solito, dopo ogni risposta sbagliata, una rete sposta ciascuno dei suoi
pesi di pochissimo nella direzione che riduce l'errore: è la discesa del
gradiente. Qui però non si può usare in questa forma, perché nessuno dice al
pilota se una singola sterzata è stata buona: il voto arriva tutto insieme a
fine gara.

Con 867 manopole si può fare a meno del gradiente e usare un metodo ispirato a
Darwin: si provano 64 piloti con le manopole regolate un po’ a caso, si tengono
quelli che hanno guidato meglio, si crea una nuova generazione di piloti
simili a loro, e si ricomincia. Il metodo richiede pazienza e consuma benzina
vera, perché qui i piloti corrono nel gioco autentico e non in un sogno:
sedici gare ciascuno per ogni generazione, e nell'articolo le generazioni sono
1.800. In tutto si arriva a quasi due milioni di gare, e alla fine il pilota
sa guidare.

`````

`````{tab} Superiore

In forma esatta, C applica al vettore d'ingresso una trasformazione affine
seguita da una tangente iperbolica:

$$
\mathbf{a}_t = \tanh\big(\mathbf{W}_c\,[\mathbf{z}_t ; \mathbf{h}_t] + \mathbf{b}_c\big),
$$

dove $[\mathbf{z}_t ; \mathbf{h}_t]$ è la concatenazione del codice visivo e
dello stato della memoria ($32 + 256 = 288$ numeri), $\mathbf{W}_c$ è una
matrice $3 \times 288$ e $\mathbf{b}_c$ è un vettore di tre bias, uno per
ciascuna azione (sterzo, acceleratore, freno). In totale i parametri sono $288
\times 3 + 3 = 867$. La tangente iperbolica aggiunge ben poco, perché si limita
a comprimere le uscite nell'intervallo $[-1, 1]$ (acceleratore e freno vengono
poi riportati in $[0, 1]$): la policy è quindi lineare, a parte questa
compressione finale.

Un controller così piccolo si può addestrare senza gradiente: gli autori
usano **CMA-ES**, una strategia evolutiva che a ogni generazione mette in gara
64 varianti del controller, stima la media e la covarianza delle migliori e da
queste estrae la generazione successiva. Con soli 867 parametri da scegliere
l'evoluzione basta, e si adatta al segnale con cui si giudica un pilota, cioè
il punteggio, che arriva solo a fine episodio.

L'evoluzione richiede però molti episodi: ogni candidato si valuta su 16
episodi e le generazioni sono 1800, per un totale di $64 \times 16 \times 1800
= 1\,843\,200$ episodi nell'ambiente vero, necessari ad addestrare il solo C
su *CarRacing*. A questi si aggiungono i 10.000 rollout casuali su cui sono
stati addestrati V e M.

Questo esperimento mette alla prova la separazione fra rappresentazione e
policy, e misura il punteggio che con essa si raggiunge. Non misura invece
l'efficienza nei campioni, che è la promessa di un modello del mondo: quella
si misura solo nell'esperimento in cui C si allena nel sogno.

`````

## Allenarsi nel sogno

Nel gioco di guida M fornisce a C il proprio stato $\mathbf{h}$, cioè
il riassunto di ciò che è successo prima. L'anello tratteggiato della
{numref}`fig-world-model-vmc` gli assegna un altro compito: il codice
$\mathbf{z}_{t+1}$ predetto da M non viene confrontato con il fotogramma vero,
ma rientra in M come ingresso del passo successivo. In questo modo il modello
genera da solo lo svolgimento del gioco, un passo dopo l'altro, senza ambiente
e senza pixel: sono codici che generano altri codici. Ha e Schmidhuber
chiamano questo circuito *dream*, **sogno**, e l'esperimento consiste in
questo: C viene addestrato soltanto dentro il sogno e poi trasferito, senza
alcuna modifica, nel gioco vero.

La parola «sogno» porta però con sé un'idea che qui non è appropriata. Un sogno
vero è sconclusionato, e da un sogno ci si aspetta che sbagli; questo invece è
una simulazione, e la si vuole fedele. Quando la simulazione si discosta dal
gioco vero, lo scarto è un difetto e non un tratto pittoresco. Per tutto il
resto la parola è adatta: il gioco è staccato, si procede a occhi chiusi, e
ciò che si vede lo inventa chi lo sta guardando.

Le dimensioni indicate finora per V, M e C (32 numeri di codice, 256 di
memoria, 867 parametri di controller) sono quelle di *CarRacing*, il gioco in
cui gli autori fanno evolvere il controller nell'ambiente vero. L'unico
esperimento addestrato dentro il sogno è quello sullo sparatutto: *Take Cover*,
uno degli scenari di VizDoom, la versione di *Doom* predisposta per la ricerca.
Su questo gioco lo schema è lo stesso, ma le dimensioni cambiano: il codice ha
64 numeri, la memoria 512 numeri e il controller 1088 parametri.[^taglie-doom]

`````{tab} Elementare

Allenarsi nel sogno somiglia al ripasso che un pilota fa a occhi chiusi la
sera prima della gara: è lo stesso pilota che, nella {doc}`sezione sul
reinforcement learning basato su modello
</DeepReinforcementLearning/model-based>`, si allenava nel sogno di Dreamer.
Il ripasso non consuma benzina e non provoca incidenti. Poiché il gioco vero è
staccato, è il sogno a tenere il punteggio: nello sparatutto il punteggio è la
durata della sopravvivenza, e M, oltre al riassunto del momento successivo,
prevede anche se sei stato colpito. Quando M decide che il colpo ti ha
raggiunto, la partita sognata finisce.

Il rischio è che, se nella tua testa una curva è più dolce di quanto sia in
pista, tu impari una traiettoria che il giorno dopo ti porta nella ghiaia.
L'errore, poi, non resta fermo: ogni curva ripassata male sposta il punto da
cui parte quella successiva, e così, più a lungo dura il ripasso, meno il
circuito immaginato somiglia a quello vero.

La velocità con cui il circuito immaginato si allontana da quello vero dipende
dal circuito. Lo sparatutto è semplice, e lì il ripasso poteva durare una
partita intera; nei giochi più ricchi i Dreamer lo terranno breve.

All'agente di Ha e Schmidhuber capitò qualcosa di più subdolo: dentro il sogno
scoprì dei *trucchi*. Trovò modi di muoversi che facevano svanire le palle di
fuoco mentre stavano per formarsi. Barava con il *proprio sogno*,
sfruttandone i difetti, come uno studente che si prepara all'esame
inventandosi domande facili. Il risultato erano punteggi splendidi nel mondo
immaginato e una figuraccia in quello vero. C'era anche un secondo difetto, di
cui l'agente non aveva colpa: quando il sogno era troppo docile, i mostri non
sparavano affatto, qualunque cosa l'agente facesse, perché M si era ridotto a
raccontare sempre la stessa storia.

Il rimedio è rendere il sogno *più capriccioso* del gioco vero, e lo si
ottiene alzando la temperatura, il cui nome viene dalla fisica: più una
sostanza è calda, più le sue particelle si agitano a caso. M non prevede una
continuazione unica, ma un ventaglio di continuazioni con le loro
probabilità, e alzando la temperatura le continuazioni improbabili escono più
spesso. Il sogno diventa dispettoso, e un trucco che ha funzionato una volta
non funziona più la volta successiva.

Alzarla troppo, però, non conviene: un sogno sregolato non somiglia più a
niente, e lì dentro non si impara nulla. Il valore giusto della temperatura si
trova per tentativi, e nello sparatutto il migliore era quello che rendeva il
sogno più capriccioso del gioco vero. Con quella temperatura l'agente
sopravvisse in media *più a lungo* nella realtà che nella propria testa: 1092
punti contro 918.

Resta un limite, che dipende dal modo in cui il sogno è nato. M ha imparato il
gioco guardando partite giocate premendo i tasti a casaccio. Il pilota è
quindi cresciuto dentro una copia del gioco ricavata da partite in cui nessuno
giocava bene, e nel sogno non può comparire ciò che in quelle partite non è
mai successo. Per i due giochi dell'articolo, che sono semplici, le partite
casuali bastavano.

Per un gioco più ricco gli autori propongono un ciclo da ripetere. Il pilota
va a correre sul serio; le partite nuove, giocate meglio e quindi ricche di
situazioni che il caso non avrebbe mai prodotto, servono a ricostruire il
sogno; nel sogno ricostruito il pilota si allena di nuovo, e poi si ricomincia.

`````

`````{tab} Superiore

Un *rollout* nel modello è la catena

$$
\mathbf{a}_t = C(\mathbf{z}_t, \mathbf{h}_t), \qquad
\mathbf{z}_{t+1} \sim P_\tau(\,\cdot \mid \mathbf{z}_t, \mathbf{a}_t, \mathbf{h}_t), \qquad
\mathbf{h}_{t+1} = \mathrm{LSTM}\big(\mathbf{h}_t,\, [\mathbf{z}_t ; \mathbf{a}_t]\big),
$$

dove la terza uguaglianza è la ricorrenza di M, ora senza alcun fotogramma che
la alimenti: il codice che entra al passo successivo è quello che M ha appena
generato. Il campionamento dalla miscela avviene a temperatura $\tau$, un
parametro che agisce in due punti: divide i logit da cui la softmax ricava i
pesi $\pi_{k,i}$, e riscala le varianze $\sigma_{k,i}^2$. L'incertezza
aumenta per $\tau > 1$ e si spegne per $\tau \to 0$, dove M diventa quasi una
LSTM deterministica che collassa su una sola moda.

Il problema strutturale è che C viene ottimizzato *rispetto a M*, e non
rispetto all'ambiente. Di conseguenza ogni errore sistematico del modello
diventa una risorsa da sfruttare, e la ricerca trova policy avversarie
rispetto al mondo interno dell'agente: nell'articolo, ad
esempio, movimenti che «estinguono» le palle di fuoco mentre si formano.

Da questo fenomeno si distingue il difetto che gli autori descrivono a parte
per $\tau = 0{,}10$: i mostri che non sparano mai, *qualunque cosa l'agente
faccia*. Questo difetto va attribuito al mode collapse di M, e non a una
policy avversaria. Con $\tau$ basso il sogno è docile e l'inganno prospera: a
$\tau = 0{,}10$ l'agente totalizza $2086 \pm 140$ nel proprio sogno e
$193 \pm 58$ nell'ambiente vero: il divario fra i due punteggi dice che il
trasferimento è fallito del tutto.

Alzare $\tau$ è il rimedio, ma fino a un certo punto, e la tabella di
*Take Cover* mostra fin dove (punteggi su 100 rollout, media e deviazione
standard; un episodio dura al più 2100 passi, e la soglia di risoluzione è
750):

| $\tau$ | nel sogno | nell'ambiente vero |
|---|---|---|
| 0,10 | $2086 \pm 140$ | $193 \pm 58$ |
| 0,50 | $2060 \pm 277$ | $196 \pm 50$ |
| 1,00 | $1145 \pm 690$ | $868 \pm 511$ |
| 1,15 | $918 \pm 546$ | $1092 \pm 556$ |
| 1,30 | $732 \pm 269$ | $753 \pm 139$ |

Osserviamo che i punteggi nell'ambiente vero non variano in modo monotono:
raggiungono il massimo a $\tau = 1{,}15$, dove l'agente va *meglio* nella
realtà che nella propria immaginazione e supera largamente la soglia di
risoluzione (750). A 1,30 il punteggio ricade a tre punti sopra quella soglia,
ma con una deviazione standard molto più stretta (139 contro 556): l'agente ha
comunque imparato, ed è meno bravo ma più regolare.

Gli autori stessi lo riconoscono: alzare $\tau$ rende più difficile per C
trovare policy avversarie, ma alzarlo troppo rende l'ambiente virtuale così
difficile che l'agente non impara alcunché, e la temperatura è quindi un
iperparametro da calibrare. L'articolo non propone alcun criterio per
sceglierla a priori, né sostiene che il valore 1,15 valga anche altrove.

Resta da dire da dove viene il sogno, perché la sua origine è il vincolo che
decide tutto. V e M sono addestrati su rollout raccolti nell'ambiente vero da
una policy casuale. Su *Take Cover* quella policy totalizza $210 \pm 108$,
contro i 1092 dell'agente finale: il modello del mondo in cui il controller
viene addestrato è stato appreso osservando una policy di gran lunga
peggiore di quella che si vuole ottenere.

Gli autori dichiarano che questi dati bastano *perché i due compiti sono
semplici*, e per ambienti più ricchi prescrivono una procedura iterativa, in
cui l'agente torna a raccogliere dati veri e il modello viene riaddestrato. Il
limite dipende quindi da ciò che la policy di raccolta ha avuto occasione di
osservare, e non solo dalla precisione di M.

In generale il disallineamento fra $P_\tau$ e la vera dinamica non si annulla:
gli errori si accumulano lungo il rollout, a una velocità che dipende da quanto
la dinamica amplifica le perturbazioni. Su *Take Cover* il sogno dura quanto
un episodio, fino a 2100 passi, e il controller addestrato al suo interno
funziona ugualmente nel gioco vero, perché il compito è semplice, come dicono
gli autori, e perché il rumore di M è stato aumentato di proposito. Negli
ambienti più ricchi la linea Dreamer contiene l'accumulo degli errori con
rollout di una quindicina di passi, che ripartono da stati visitati davvero.

`````

L'accumulo degli errori è un fatto che di solito si legge e si accetta senza
averlo mai visto. La {numref}`fig-sogno-diverge` lo mostra sul mondo più
piccolo che si possa immaginare: un'altalena che qualcuno continua a spingere.
L'altalena va avanti e indietro, e a ogni passaggio perde un po’ di slancio
per l'attrito e ne riceve un po’ dalla spinta. Nell'intervallo disegnato
prevale la spinta, e l'ampiezza delle oscillazioni cresce.

Il modello che simula l'altalena sbaglia una cosa sola: la frazione di slancio
che si conserva a ogni passaggio, che per il modello è 0,9973 invece di 0,97.
Letto in questo modo, l'errore sembra piccolo: il valore del modello è appena
il 2,8 per cento più alto di quello vero. Se lo si guarda dalla parte
dell'attrito, però, l'errore è grande: il modello crede che a ogni passaggio si
perda lo 0,27 per cento dello slancio invece del 3, cioè vede meno di un decimo
dell'attrito vero. La spinta, poi, arriva quasi allo stesso ritmo a cui
l'altalena oscillerebbe da sola, che è il caso in cui un attrito sbagliato ha
l'effetto maggiore.

```{figure} ../figures/sogno-diverge.svg
:name: fig-sogno-diverge
:alt: "Due curve che oscillano come un'altalena partono dallo stesso punto e restano sovrapposte per una quindicina di passi, tanto da sembrare una sola; poi si separano sempre di più. L'asse orizzontale conta i passi, quello verticale dice dove si trova l'altalena. Una fascia ombreggiata copre la parte finale del grafico, da dove lo scarto ha superato la tolleranza in poi."
:width: 92%

La stessa partenza e la stessa spinta, due altalene quasi identiche: una vera e
una immaginata. Per sedici passi il sogno è una fotocopia della realtà; poi si
stacca. La fascia ombreggiata, a destra della riga tratteggiata, comincia dove
lo scarto peggiore fin lì ha superato la soglia di tolleranza scelta: da lì in
avanti il sogno non serve più ad allenare nessuno.
```

La dinamica della figura si scrive in due righe, e un breve programma ne
ricava i numeri che contano:

```python
import math

def altalena(a, passi=28):
    """La posizione passo per passo; a è la parte di slancio che sopravvive."""
    x, v, posizioni = 0.0, 0.0, []
    for t in range(passi):
        posizioni.append(x)
        # richiamo verso il centro, attrito, spinta periodica
        v += -0.35 * x - (1 - a) * v + 0.30 * math.sin(0.55 * t)
        x += v
    return posizioni

vera, sognata = altalena(0.97), altalena(0.9973)
scarto = [abs(p - q) for p, q in zip(vera, sognata)]
record = [max(scarto[:t + 1]) for t in range(len(scarto))]  # il peggiore fin lì

def passi_affidabili(tolleranza):
    return next(t for t, r in enumerate(record) if r > tolleranza)

# senza spinta e con a = 0.97, gli autovalori della dinamica hanno angolo
# arccos((a + 0.65) / (2 radice di a)): è il ritmo a cui l'altalena va da sola
ritmo = math.acos((0.97 + 0.65) / (2 * math.sqrt(0.97)))
n = passi_affidabili(0.25)
print(f"slancio che sopravvive: {100 * (0.9973 / 0.97 - 1):.1f}% in più; "
      f"attrito visto dal modello: {(1 - 0.9973) / (1 - 0.97):.2f} del vero")
print(f"ritmo proprio: {ritmo:.2f} radianti per passo, "
      f"ritmo della spinta: 0.55")
print(f"scarto al passo 17: {scarto[17]:.2f}, al passo 19: {scarto[19]:.2f}")
print(f"passi affidabili: {n} con tolleranza 0.25, "
      f"{passi_affidabili(0.50)} con 0.50")
print(f"escursione nei primi {n} passi: {max(vera[:n]) - min(vera[:n]):.2f}, "
      f"su tutti i {len(vera)}: {max(vera) - min(vera):.2f}")
```

```text
slancio che sopravvive: 2.8% in più; attrito visto dal modello: 0.09 del vero
ritmo proprio: 0.61 radianti per passo, ritmo della spinta: 0.55
scarto al passo 17: 0.43, al passo 19: 0.06
passi affidabili: 16 con tolleranza 0.25, 21 con 0.50
escursione nei primi 16 passi: 5.38, su tutti i 28: 10.07
```

La {numref}`fig-sogno-diverge` mette in evidenza tre caratteristiche dello
scarto fra le due altalene, e nessuna delle tre si vede in un singolo
fotogramma.

La prima è che l'inizio è identico. Chi guardasse solo i primi passi
concluderebbe che il modello è ottimo, ed è così che di solito si
valuta un modello del mondo: lo si fa partire da una situazione vera, gli si
chiede che cosa succede subito dopo, si misura l'errore e si riparte da
un'altra situazione vera. Un modello che supera a pieni voti questa prova può
fallire non appena lo si lascia proseguire per venti passi senza farlo
ripartire dal vero, come accade nella figura.

Per questo [un modello del mondo si giudica anche lasciandolo proseguire da
solo per molti passi, oppure dal risultato dell'agente che si allena al suo
interno]{.pt-matita}.

La seconda caratteristica, a prima vista, sembra smentire l'accumulo degli
errori. La distanza fra le due altalene, misurata passo per passo, a tratti si
riduce: al passo 17 vale 0,43 e al 19 è scesa a 0,06, perché oscillando le due
altalene ogni tanto si ritrovano per caso dalla stessa parte. Il record invece,
cioè lo scarto peggiore registrato fino a quel passo, non diminuisce mai, ed è
l'unica misura onesta della qualità di un sogno: un modello che al passo 19
sembra tornato preciso ha già sbagliato di 0,43, e passa quasi per il punto
giusto con una velocità sbagliata, da cui partono tutti i passi successivi.

La terza caratteristica è che il numero di passi affidabili non dipende solo
dal modello, ma anche da quanto scarto si è disposti a tollerare. Nella figura
la tolleranza è 0,25, e per capire se è tanto o poco basta confrontarla con il
movimento dell'altalena: nei sedici passi affidabili l'altalena oscilla su
un'escursione di 5,38 unità, quindi lo scarto accettato è meno di un ventesimo
del movimento.[^scala-altalena]

La tolleranza è una scelta, e cambiandola cambia la risposta: chi accetta uno
scarto doppio, 0,50, ottiene ventuno passi affidabili invece di sedici. Per
questo chi non dichiara la tolleranza non dichiara nemmeno l’**orizzonte**,
cioè il numero di passi entro cui ci si può fidare del sogno.

La figura non dice *con quale velocità* lo scarto cresca, e questa
velocità non va dedotta dall'esempio: dipende da quanto il sistema amplifica le
perturbazioni che riceve, e un'altalena spinta quasi al proprio ritmo le
amplifica parecchio. La {doc}`sezione sul reinforcement learning basato su
modello </DeepReinforcementLearning/model-based>` tratta questa dipendenza in
modo formale, e mostra che con una dinamica abbastanza mite lo scarto, invece
di esplodere, si stabilizza.

## Dai sogni ai diamanti: la linea Dreamer

*World Models* era una dimostrazione su due videogiochi, e trasformarla in un
metodo generale è stata in buona parte l'opera di Danijar Hafner e dei suoi
colleghi. Dreamer (2020) impara i comportamenti senza quasi mai uscire dal
proprio modello: le partite su cui si allena sono tutte immaginate, e sono
immaginate nello spazio dei codici, non in quello dei pixel. Ciascuna di queste
partite immaginate è una sequenza di passi, ognuno generato dal precedente, e
si chiama *rollout*, come il sogno di Ha e Schmidhuber; la parola si usa anche
per le partite vere, quando vengono raccolte una mossa alla volta.

Da quei rollout imparano due reti che lavorano in coppia, già incontrate nella
{doc}`sezione sul gradiente di policy
</DeepReinforcementLearning/policy-gradient>`: l’attore, che sceglie la
mossa, e il critico, che stima il valore della situazione in cui l'attore si è
venuto a trovare. Grazie al critico l'attore sa subito se ha scelto bene,
invece di dover aspettare la fine della partita.

DreamerV2 (ICLR 2021) è il primo agente che raggiunge il livello umano sui 55
giochi Atari del banco di prova imparando i comportamenti soltanto dentro un
modello del mondo addestrato con un obiettivo suo, separato da quello
dell'agente {cite}`hafner2021mastering`. In questo contesto «livello umano» è
una misura aggregata: il punteggio di ogni gioco viene normalizzato (0 per chi
preme tasti a caso, 1 per un giocatore professionista), e la mediana sui 55
giochi supera 1.

Per confronto, sei anni prima il DQN era arrivato al livello di un collaudatore
umano professionista su 49 giochi, con più del 75% del punteggio del
collaudatore in 29 di essi {cite}`mnih2015human`, ma facendo tutte le sue prove
nel gioco vero. {doc}`MuZero </DeepReinforcementLearning/model-based>` (arXiv
2019, *Nature* 2020), invece, si costruisce un modello di tutt'altro genere,
utile per cercare la mossa al momento di agire e non per generare ciò che si
vedrà.

DreamerV3, pubblicato su *Nature* nel 2025 {cite}`hafner2023mastering`,
affronta più di 150 compiti (robot simulati, Atari, navigazione 3D) con la
stessa identica configurazione, senza adattamenti per i singoli domini. Il
risultato più rappresentativo riguarda *Minecraft*: applicato senza modifiche,
DreamerV3 è il primo algoritmo che raccoglie diamanti partendo da zero, senza
dimostrazioni umane e senza un curriculum, cioè senza che nessuno gli abbia
proposto gli esercizi in ordine dal più facile al più difficile.

Il diamante è l'ultima di una catena di dodici tappe (il tronco, le assi, il
banco da lavoro, i picconi di legno e di pietra, il ferro da fondere, il
piccone di ferro, e così via), e l'ambiente premia ciascuna tappa la prima
volta che viene raggiunta. I premi sono rari, ma non c'è soltanto quello
finale.

Il risultato vale in condizioni precise. L'ambiente è costruito dagli autori
a partire da MineRL, con le azioni scelte da un menu e partite che durano al più
mezz'ora. In cento milioni di passi tutti e dieci gli agenti addestrati
trovano almeno un diamante, ma a fine addestramento il diamante viene raccolto
nello 0,4% delle partite. Si tratta comunque del tipo di compito su cui il DQN
si blocca, come mostra la {doc}`sezione sull'esplorazione e la ricompensa
</DeepReinforcementLearning/esplorazione-e-ricompensa>` con *Montezuma's
Revenge*.

In sintesi, i world model sono la risposta model-based a un limite dei metodi
model-free: la grande quantità di esperienza che richiedono. Ogni interazione
vera con l'ambiente, cioè ogni campione nel lessico del rinforzo, migliora non
solo le stime dei valori ma anche il modello, e [il modello genera poi altre
esperienze al solo costo del calcolo]{.pt-matita}.

`````{tab} Elementare

Ogni esperienza vera, per il DQN {cite}`mnih2015human`, serve solo a correggere
di pochissimo le sue valutazioni, come uno studente che di un'intera lezione
ricorda una riga sola. Un world model ricava molto di più dalla stessa
esperienza: ogni partita vera migliora la copia interna del gioco, e dentro la
copia ci si può allenare quanto si vuole, al solo costo dell'elettricità.

Questa idea è già comparsa, in piccolo, con Dyna, l'architettura della
{doc}`sezione sul reinforcement learning basato su modello
</DeepReinforcementLearning/model-based>` con cui nel 1990 Richard Sutton
faceva alternare a un agente mosse vere e mosse «ripassate» in un modellino
imparato del labirinto {cite}`sutton1990integrated`. Dyna, che si muove in un
labirinto a caselle, è un antenato dei sogni di Dreamer.

Il limite è che ciò che si impara nella copia vale quanto la copia. Se il
modellino mette un muro dove il labirinto vero ha un corridoio, ad esempio,
l'agente impara benissimo a evitare un muro che non esiste. Dove invece le
partite vere costano poco, giocarle direttamente resta una strategia
competitiva, e il confronto fra chi si allena nel sogno e chi prova
nel gioco vero è ancora aperto.

`````

`````{tab} Superiore

Un metodo *model-free* come il DQN stima direttamente valori o policy
dall'esperienza; un metodo *model-based* impara anche un modello della dinamica
$p(s_{t+1} \mid s_t, a_t)$ e lo usa per generare transizioni sintetiche. Dyna
{cite}`sutton1990integrated` è lo schema capostipite: gli aggiornamenti di $Q$
usano sia transizioni reali sia transizioni simulate dal modello appreso, e
combinano così apprendimento e pianificazione. I Dreamer ne sono gli eredi
nell'apprendimento profondo, ma il modello che usano ha un'origine precedente:
l'RSSM (il modello ricorrente a spazio di stati) è stato introdotto un anno
prima da PlaNet {cite}`hafner2019learning`, per pianificare dentro lo spazio
latente.

Qui, come in DreamerV3, $\phi$ raccoglie tutti i parametri del modello del
mondo, decoder compreso, e $\theta$ quelli dell'attore: non sono i $\phi$ e
$\theta$ dell'encoder e del decoder di World Models. Il modello è formato da
una memoria deterministica $\mathbf{h}_t = f_\phi(\mathbf{h}_{t-1},
\mathbf{z}_{t-1}, a_{t-1})$, da un codice stocastico $\mathbf{z}_t \sim
q_\phi(\mathbf{z}_t \mid \mathbf{h}_t, \mathbf{x}_t)$ che osserva il
fotogramma, e da un predittore $\hat{\mathbf{z}}_t \sim
p_\phi(\hat{\mathbf{z}}_t \mid \mathbf{h}_t)$ che stima il codice senza
osservare il fotogramma ed è quello che opera nel sogno. Teste separate
predicono l'osservazione, la ricompensa e la continuazione $c_t$
dell'episodio. La loss del modello è una variante dell'ELBO sequenziale,

$$
\mathcal{L}(\phi) = \mathbb{E}_{q_\phi}\Big[\sum_{t=1}^{T}\big(
\beta_{\text{pred}}\mathcal{L}_{\text{pred}}
+ \beta_{\text{dyn}}\mathcal{L}_{\text{dyn}}
+ \beta_{\text{rep}}\mathcal{L}_{\text{rep}}\big)\Big],
$$

dove $\mathcal{L}_{\text{pred}} = -\ln p_\phi(\mathbf{x}_t \mid \mathbf{z}_t,
\mathbf{h}_t) - \ln p_\phi(r_t \mid \mathbf{z}_t, \mathbf{h}_t) - \ln
p_\phi(c_t \mid \mathbf{z}_t, \mathbf{h}_t)$ raccoglie i termini delle tre
teste. La KL fra la distribuzione dell'encoder e quella del predittore,
$q_\phi$ e $p_\phi$, è divisa in due termini, con lo stop-gradient
$\mathrm{sg}$ applicato a lati opposti. Il termine $\mathcal{L}_{\text{dyn}} =
\max\big(1, D_{\mathrm{KL}}[\mathrm{sg}(q_\phi) \,\|\, p_\phi]\big)$ addestra
il predittore, mentre $\mathcal{L}_{\text{rep}} = \max\big(1,
D_{\mathrm{KL}}[q_\phi \,\|\, \mathrm{sg}(p_\phi)]\big)$ spinge l'encoder a
produrre codici che il predittore riesca a prevedere. I pesi sono
$\beta_{\text{pred}} = \beta_{\text{dyn}} = 1$ e $\beta_{\text{rep}} = 0{,}1$.
La soglia di un nat (*free bits*) annulla il gradiente delle due KL quando sono
già piccole, così che il latente non si riduca a una dinamica banale.

Attore e critico si addestrano dentro rollout immaginati di una quindicina di
passi, per contenere l'accumulo degli errori del modello. Il critico $p_\psi$
minimizza $-\sum_t \ln p_\psi(R^\lambda_t \mid \mathbf{s}_t)$ sul
$\lambda$-ritorno $R^\lambda_t = r_t + \gamma c_t\big[(1-\lambda)\,
v(\mathbf{s}_{t+1}) + \lambda R^\lambda_{t+1}\big]$, con $R^\lambda_T =
v(\mathbf{s}_T)$, $\mathbf{s}_t = (\mathbf{h}_t, \mathbf{z}_t)$,
$v(\mathbf{s}_t)$ il valore atteso della distribuzione $p_\psi$ del critico,
$\gamma = 0{,}997$ e $\lambda = 0{,}95$. Questo ritorno combina la ricompensa
sognata con il valore stimato oltre l'orizzonte. L'attore $\pi_\theta$
massimizza

$$
\sum_{t}\Big(\mathrm{sg}\Big[\frac{R^\lambda_t - v(\mathbf{s}_t)}{\max(1, S)}\Big]\ln \pi_\theta(a_t \mid \mathbf{s}_t)
+ \eta\, H\big[\pi_\theta(\cdot \mid \mathbf{s}_t)\big]\Big),
\qquad \eta = 3 \cdot 10^{-4},
$$

dove $S$ è l'ampiezza fra i percentili 5 e 95 dei ritorni (stimata con una
media mobile) e $H$ è l'entropia della policy. Si tratta di REINFORCE applicato
a tutte le azioni: la prima versione di Dreamer retropropagava il ritorno
attraverso la dinamica, mentre DreamerV2 {cite}`hafner2021mastering` usava
REINFORCE sulle sole azioni discrete.

Gli stessi iperparametri funzionano su domini diversi grazie a un insieme di
tecniche di robustezza; di quattro di esse gli autori misurano l'effetto
togliendole una alla volta: il bilanciamento delle due KL con i free bits, che
incide più di tutte; il passaggio delle osservazioni vettoriali attraverso
$\mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x|+1)$; la predizione di ricompense
e valori come distribuzione categoriale su intervalli spaziati in modo
esponenziale, con il bersaglio ripartito fra i due intervalli adiacenti
(codifica *two-hot*); la normalizzazione dei ritorni per $\max(1, S)$. A queste
si aggiunge l’1% di distribuzione uniforme mescolato a ogni distribuzione
categoriale, perché nessuna diventi deterministica {cite}`hafner2023mastering`.

Su *Minecraft* l'agente riceve inoltre un vettore con il massimo raggiunto da
ciascun oggetto dell'inventario, che gli indica quali tappe ha già superato.
La rottura dei blocchi segue la regola di un lavoro precedente, perché
per una policy che campiona le mosse sarebbe difficile tenere premuto un tasto
a lungo.

Quanto al calcolo, VPT (che usava dati umani) richiedeva 720 GPU per nove
giorni, mentre a DreamerV3 basta una sola GPU per lo stesso tempo. Il
vantaggio dell'approccio è l'efficienza nei campioni, e il suo limite è la
qualità del modello: la policy è buona quanto il sogno in cui è stata
addestrata, e su dinamiche caotiche o eventi rari i modelli restano il punto
debole. Il confronto con i metodi model-free, competitivi quando i campioni
costano poco, è tutt'altro che chiuso.

`````

«World model» è anche il nome che si dà ai grandi modelli generativi di video,
presentati come simulatori del mondo fisico. La parentela concettuale esiste,
e la prova da superare è la stessa del sogno di Ha e Schmidhuber: sostenere un
intero addestramento al proprio interno, cioè far crescere un agente che poi,
riportato nel mondo esterno, funzioni. Qualche lavoro comincia a mostrare che
la prova si può superare: Yang e colleghi, ad esempio, addestrano una policy
dentro un simulatore video appreso e la trasferiscono su un robot vero senza
ulteriori modifiche {cite}`yang2024learning`.

Nel settembre 2025 la linea Dreamer ha poi compiuto il passo che la
ricongiunge ai generatori di video. Dreamer 4 costruisce un modello del mondo
basato su un Transformer, abbastanza veloce da girare in tempo reale su una
scheda grafica, e lo impara da 2.500 ore di partite a *Minecraft* giocate da
persone. Poi addestra la policy, prima imitando quelle partite e poi per
rinforzo soltanto dentro il modello, senza mai accedere al gioco durante
l'addestramento {cite}`hafner2025training`. È il primo agente che ottiene
diamanti in questo modo: in partite di un'ora, guidato da una sequenza di
compiti intermedi, ci riesce nello 0,7% dei casi.

In un esperimento separato, lo stesso modello impara l'effetto delle azioni sul
mondo anche da pochi dati. Disponendo dei comandi registrati per sole 100 ore
su 2.500, raggiunge più dell’80% dell'accuratezza di generazione. La
percentuale si misura su una scala che parte dal modello senza alcun comando e
arriva al modello con tutti i comandi. Per
il resto il modello impara dai video senza comandi, secondo la logica dei
{doc}`simulatori video </WorldModels/simulatori-e-dibattito>` come Genie. Si
tratta però di un videogioco e non di un robot, e fin dove possa arrivare
questa strada è ancora una domanda aperta.

## I tre moduli in PyTorch

Lo scheletro di V, M e C occupa poche righe, e i commenti riportano le
dimensioni di ogni tensore. Manca tutta la parte di addestramento: i tre
moduli nascono con pesi casuali e non imparano nulla. Il codice mostra il
percorso dei dati, cioè quale modulo passa che cosa a quale altro, e questo
percorso è quello del modello vero.

```python
import torch
from torch import nn

class EncoderVAE(nn.Module):
    """V: comprime un fotogramma 3x64x64 in un codice z di 32 numeri."""
    def __init__(self, dim_z=32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2), nn.ReLU(),    # -> (32, 31, 31)
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),   # -> (64, 14, 14)
            nn.Conv2d(64, 128, 4, stride=2), nn.ReLU(),  # -> (128, 6, 6)
            nn.Conv2d(128, 256, 4, stride=2), nn.ReLU(), # -> (256, 2, 2)
            nn.Flatten(),                                # -> 1024
        )
        self.mu = nn.Linear(1024, dim_z)       # media del codice
        self.logvar = nn.Linear(1024, dim_z)   # log-varianza del codice

    def forward(self, x):                      # x: (B, 3, 64, 64)
        h = self.conv(x)                       # (B, 1024)
        mu, logvar = self.mu(h), self.logvar(h)
        eps = torch.randn_like(mu)             # riparametrizzazione
        return mu + torch.exp(0.5 * logvar) * eps   # z: (B, 32)

class ModelloRNN(nn.Module):
    """M: dato il codice e l'azione, predice il codice del passo dopo.
    (Versione deterministica; il paper usa una miscela di gaussiane.)"""
    def __init__(self, dim_z=32, dim_a=3, dim_h=256):
        super().__init__()
        self.lstm = nn.LSTM(dim_z + dim_a, dim_h, batch_first=True)
        self.testa = nn.Linear(dim_h, dim_z)   # media del prossimo z

    def forward(self, z, a, stato=None):       # z: (B, T, 32), a: (B, T, 3)
        ingresso = torch.cat([z, a], dim=-1)   # (B, T, 35)
        h, stato = self.lstm(ingresso, stato)  # h: (B, T, 256)
        return self.testa(h), stato            # z predetto: (B, T, 32)

class Controller(nn.Module):
    """C: policy lineare da codice e memoria all'azione."""
    def __init__(self, dim_z=32, dim_h=256, dim_a=3):
        super().__init__()
        self.lineare = nn.Linear(dim_z + dim_h, dim_a)   # 288*3+3 = 867

    def forward(self, z, h):                   # z: (B, 32), h: (B, 256)
        # azioni in [-1, 1]; gas e freno andrebbero poi riportati in [0, 1]
        return torch.tanh(self.lineare(torch.cat([z, h], dim=-1)))
```

Il circuito del sogno si realizza con dieci passi interamente nello spazio dei
codici, in cui M fa da ambiente a sé stesso. Le azioni sono casuali;
nell'addestramento vero le sceglierebbe C, e il punteggio ottenuto nel sogno
guiderebbe l'evoluzione dei suoi pochi parametri: 867 con le dimensioni di
*CarRacing* usate nello scheletro, 1088 su *Take Cover*, che è il gioco in cui
il sogno è servito per l'addestramento.

Lo scheletro ha due limiti. Il primo è che questo M predice *un* codice solo e
non un ventaglio di continuazioni possibili, quindi non ha una temperatura,
perché non ci sono probabilità da rimescolare.

Il secondo è che, con i pesi casuali, il sogno dimentica subito da dove è
partito: cambiare il fotogramma iniziale, che è la prima prova che viene in
mente, non produce alcun effetto visibile.

```python
V, M, C = EncoderVAE(), ModelloRNN(), Controller()
for nome, rete in (("V, solo l'encoder", V), ("M, senza la miscela", M),
                   ("C", C)):
    print(f"{nome}: {sum(p.numel() for p in rete.parameters())} parametri")

x = torch.rand(1, 3, 64, 64)     # un fotogramma finto: batch 1, RGB, 64x64
z = V(x).unsqueeze(1)            # (1, 1, 32): il codice, come sequenza di 1 passo
stato = None                     # memoria (h, c) della LSTM, vuota all'inizio

for t in range(10):              # dieci passi di sogno: nessun ambiente
    a = torch.rand(1, 1, 3) * 2 - 1        # azione casuale in [-1, 1]
    z, stato = M(z, a, stato)              # il codice sognato: (1, 1, 32)

# il controller legge codice e memoria e restituisce i tre comandi
h = stato[0].squeeze(0)          # stato nascosto della LSTM: (1, 256)
comandi = C(z.squeeze(1), h)     # (1, 3): sterzo, acceleratore, freno
```

```text
V, solo l'encoder: 755744 parametri
M, senza la miscela: 308256 parametri
C: 867 parametri
```

Il pilota è minuscolo e coincide con quello dell'articolo. Gli altri due moduli
no, per ragioni dichiarate: di V lo scheletro contiene solo l'encoder, mentre i
4,3 milioni dell'articolo comprendono il decoder; M non ha la testa a miscela,
che nell'articolo lo porta a 422.368 parametri.

Il secondo limite si misura con poche righe di codice. Si parte da cinque
fotogrammi diversi invece che da uno, si applicano a tutti e cinque le stesse
identiche azioni, e si misura quanto restano distanti fra loro i cinque codici
sognati e i cinque comandi finali. La prova si ripete con quaranta
inizializzazioni diverse, perché il risultato dipende dai pesi di partenza.

```python
import statistics

@torch.no_grad()
def quanto_dimentica(seme):
    """Cinque partenze diverse, le stesse azioni: quanto restano distanti?"""
    torch.manual_seed(seme)
    V, M, C = EncoderVAE(), ModelloRNN(), Controller()
    z = V(torch.rand(5, 3, 64, 64)).unsqueeze(1)          # (5, 1, 32)
    prima = torch.cdist(z[:, 0], z[:, 0]).max()           # distanza massima
    stato = None
    for t in range(10):
        a = (torch.rand(1, 1, 3) * 2 - 1).expand(5, 1, 3)  # la stessa per tutti
        z, stato = M(z, a, stato)
    dopo = torch.cdist(z[:, 0], z[:, 0]).max()
    comandi = C(z[:, 0], stato[0][0])                     # (5, 3)
    divario = (comandi.max(dim=0).values - comandi.min(dim=0).values).max()
    return (prima / dopo).item(), divario.item()

prove = [quanto_dimentica(seme) for seme in range(40)]
fattori = [f for f, _ in prove]
basso, alto, mezzo = (round(v, -2) for v in          # alle centinaia
                      (min(fattori), max(fattori), statistics.median(fattori)))
print(f"distanza fra i codici, dopo dieci passi: divisa per {basso:.0f}"
      f"-{alto:.0f}, mediana {mezzo:.0f}")
print(f"comandi finali: mai più lontani di {max(d for _, d in prove):.4f}")
```

```text
distanza fra i codici, dopo dieci passi: divisa per 2600-4900, mediana 3300
comandi finali: mai più lontani di 0.0014
```

Dieci passi di sogno bastano a dividere per qualche migliaio la distanza fra
cinque partenze diverse, e i comandi finali differiscono al più di un millesimo
e mezzo. In altri termini, una ricorrenza con i pesi casuali non ricorda da
dove è partita, e si comporta all'opposto di un M addestrato, la cui memoria
serve a conservare il passato.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un world model è una copia interna del mondo, appresa e ridotta
  all'essenziale: dentro questa copia pensare e sbagliare ha un costo quasi
  nullo.
- Lo schema di Ha e Schmidhuber (2018) è formato da tre moduli. V guarda e
  riassume: da un'immagine di 12.288 numeri ne ricava 32. M ricorda e prevede:
  dati il riassunto del momento e la mossa scelta, dice come potrebbe
  continuare la partita, e non lo dice con una certezza ma con un ventaglio di
  possibilità. C decide, ed è piccolissimo: 867 manopole nel gioco di guida,
  1088 nello sparatutto. La tesi dell'articolo si riassume così: se i primi
  due hanno capito il mondo, al terzo basta un riflesso.
- Il sogno è ciò che succede quando si stacca il gioco e M genera da solo la
  partita, un passo dopo l'altro. Il rischio è quello dello studente che si
  prepara all'esame inventandosi domande facili: l'agente scopre i difetti del
  proprio sogno e li sfrutta (certi suoi movimenti spegnevano le palle di fuoco
  mentre si formavano). Il rimedio è rendere il sogno più capriccioso del mondo
  vero, ma con misura: se è troppo capriccioso, lì dentro non si impara più
  niente.
- Allenato in questo modo e riportato nel gioco vero senza alcuna modifica,
  l'agente di *Doom* supera la soglia oltre la quale il livello si considera
  risolto.
- Negli anni successivi gli agenti Dreamer portano l'idea a maturità.
  DreamerV3 (*Nature*, 2025) impara più di 150 compiti diversi con le stesse
  impostazioni, e in *Minecraft* arriva a scavare diamanti senza che nessuno
  gli abbia mai mostrato come si fa, anche se a fine addestramento li trova in
  quattro partite su mille. Dreamer 4 (2025) raggiunge i diamanti allenandosi
  soltanto dentro un modello imparato da partite registrate, senza mai giocare.
- Il vantaggio è l'esperienza risparmiata: chi ha un modello si allena nella
  propria testa, al solo costo del calcolo, mentre chi non ce l'ha deve provare
  tutto nel mondo vero (nel gioco di guida, dove il pilota correva sul serio,
  sono serviti quasi due milioni di gare). Il limite è sempre lo stesso: una
  strategia è buona quanto il sogno in cui è cresciuta, e un sogno è buono
  quanto le partite che gli sono state fatte guardare.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un world model è una copia interna dell'ambiente, compressa e appresa: al
  suo interno pensare e sbagliare ha un costo quasi nullo.
- L'architettura di Ha e Schmidhuber (2018) comprende V, un VAE che comprime il
  fotogramma in 32 numeri; M, una MDN-RNN che riceve in ingresso
  $[\mathbf{z}_t ; \mathbf{a}_t]$ e predice la *distribuzione* del prossimo
  codice; C, una policy lineare. L'intelligenza sta nel modello, non nel
  controller.
- Le dimensioni cambiano con il gioco, e conta sapere a quale gioco si
  riferiscono: su *CarRacing* ($\mathbf{z}$ a 32 numeri, LSTM a 256 unità, C a
  867 parametri) il controller è evoluto nell'ambiente vero; l'esperimento
  addestrato solo nel sogno è *VizDoom: Take Cover*, con $\mathbf{z}$ a 64,
  LSTM a 512 e C a 1088 parametri.
- Il sogno è un rollout in cui M alimenta se stesso. V e M, però, sono stati
  appresi su rollout raccolti nel mondo vero da una policy casuale, e gli
  autori dichiarano che questi dati bastano *perché i compiti sono semplici*;
  per ambienti più ricchi prescrivono una raccolta iterativa. Su *Take Cover*
  il sogno dura un episodio intero (fino a 2100 passi), mentre i Dreamer lo
  limitano a 15 passi.
- Il rischio del sogno è che C ne sfrutti i difetti, come accade con le palle
  di fuoco spente mentre si formano. I mostri che non sparano a $\tau$ bassa
  sono invece un mode collapse di M, e non una policy trovata da C. Il rimedio
  è alzare la temperatura $\tau$, senza esagerare: su *Take Cover* l'ottimo è
  $\tau = 1{,}15$ (1092 nel mondo vero contro 868 a $\tau = 1$), e già a 1,30
  il punteggio ricade a 753, tre punti sopra la soglia di risoluzione.
- La linea Dreamer porta l'idea a maturità. DreamerV3 (*Nature*, 2025) impara
  nell'immaginazione latente su rollout brevi (una quindicina di passi), usa
  gli stessi iperparametri su più di 150 compiti e trova i diamanti in
  Minecraft senza dimostrazioni umane, con dodici tappe premiate e il diamante
  nello 0,4% delle partite a fine addestramento. Dreamer 4 (2025) ottiene i
  diamanti partendo da dati registrati: addestra la policy prima per imitazione
  su quei dati, poi per rinforzo soltanto nel modello.
- Questo approccio è la risposta model-based al grande numero di campioni
  richiesto dal DQN, e ha un antenato preciso: Dyna di Sutton (1990). Il
  guadagno in efficienza, però, vale dove la policy cresce nel sogno: su
  *CarRacing*, per addestrare C, servono circa 1,8 milioni di episodi veri. Il
  limite resta la qualità del modello, e prima ancora la copertura dei dati da
  cui il modello è stato appreso.
```

`````

[^taglie-doom]: Chi prova a rifare quel 1088 sommando $64 + 512$ non ci arriva,
    e la ragione è una differenza vera: su *Take Cover* il controller legge
    anche il secondo dei due riassunti che una LSTM si porta dietro (lo stato
    di *cella*, $\mathbf{c}_t$), quindi in ingresso ha $64 + 512 + 512 = 1088$
    numeri, e da lì ricava un comando solo: un numero fra $-1$ e $1$ diviso in
    tre fette, che dicono se andare a sinistra, restare fermo o andare a
    destra. Il 1088 dell'articolo è il numero dei parametri, e coincide con la
    larghezza dell'ingresso perché il comando è uno solo e il termine costante
    non c'è: su quel gioco la formula del controller è
    $a_t = \mathbf{W}_c[\mathbf{z}_t ; \mathbf{h}_t ; \mathbf{c}_t]$, senza il
    $\mathbf{b}_c$ che invece compare su *CarRacing*.

[^scala-altalena]: Il confronto va fatto sui passi buoni. Prendendo tutto il
    tracciato l'escursione quasi raddoppia, ma i suoi estremi cadono dopo
    la rottura, cioè dentro il tratto che stiamo dichiarando inaffidabile:
    dividere per quelli farebbe sembrare la tolleranza più piccola di quello
    che è.

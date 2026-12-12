---
titolo_ricerca: "GAN: due reti in gara per generare immagini"
descrizione: "Come funzionano le GAN, le Generative Adversarial Networks:
  generatore e discriminatore in competizione in un gioco a somma zero, da
  Goodfellow in poi."
---
# Generative Adversarial Networks

```{image} ../figures/aperture/gan.png
:class: pt-apertura only-light
:width: 100%
:alt: Due figure a un tavolino: una dipinge un quadro, l'altra lo esamina con una lente d'ingrandimento.
```

```{image} ../figures/aperture/gan-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Due figure a un tavolino: una dipinge un quadro, l'altra lo esamina con una lente d'ingrandimento.
```

L'idea delle GAN nasce una sera del 2014 in un bar di Montréal, «Les 3
Brasseurs», e a raccontarla è stato lo stesso Ian Goodfellow
{cite}`giles2018ganfather`. Goodfellow, allora dottorando nel laboratorio di
Yoshua Bengio, sta festeggiando un collega che ha appena discusso la tesi,
quando alcuni amici gli chiedono aiuto. Vogliono un programma che crei
fotografie da solo, e il loro metodo parte da un'analisi statistica degli
elementi di cui è fatta una fotografia: ad esempio quanto spesso due pixel
vicini hanno lo stesso colore, o quali sfumature compaiono insieme. Da queste
statistiche vorrebbero costruire un'immagine nuova che le rispetti tutte.

Goodfellow obietta che così non funzionerà: un metodo del genere
richiederebbe una quantità enorme di calcoli. Nel frattempo gli viene un'idea
diversa: e se invece di una rete sola se ne usassero *due*, una che fabbrica
immagini e una che cerca di smascherarle, e le si mettesse in competizione?

Tornato a casa, Goodfellow scrive il codice fino a notte fonda, e il programma
funziona al primo tentativo. Da quella notte nasce l'articolo *Generative
Adversarial Nets* {cite}`goodfellow2014generative`, che introduce le
**generative adversarial networks**, in italiano reti generative avversarie:
reti che producono qualcosa di nuovo e che imparano a farlo sfidandosi.

## Generare, non classificare

Abbiamo già incontrato reti che *producono* qualcosa, come un modello
linguistico che scrive la parola successiva o un sintetizzatore che legge un
testo ad alta voce. Durante l'addestramento, entrambe avevano accanto la
risposta giusta: la parola che nel testo veniva davvero dopo, e l'onda sonora
reale di quella frase. Nel sintetizzatore vocale, e prima
ancora nei {doc}`codec neurali
</Audio/codec-neurali>`, c'era già una seconda rete addestrata a riconoscere i
falsi; questa rete però si aggiungeva al confronto con l'onda vera, e non lo
sostituiva.

Una rete che deve disegnare un gatto mai esistito, invece, non ha una risposta
giusta e non può averla: non esiste un originale da mettere accanto al
risultato per misurare, punto per punto, di quanto se ne discosti. Le GAN
nascono per rispondere a una domanda precisa: come si insegna a una rete a
produrre dati nuovi e plausibili, quando non c'è niente con cui confrontarli?

Il {doc}`capitolo sui modelli latenti </ModelliLatenti/overview>` ha appena
dato una risposta. Si scrive la verosimiglianza $p_\theta(\mathbf{x})$,
cioè quanto il modello ritiene probabile un dato; poiché calcolarla
esattamente non è possibile, si fa crescere un suo limite inferiore, l'ELBO.
Le GAN seguono la strada opposta, e da questa scelta discende tutto il resto:
[la verosimiglianza non si scrive affatto, e al suo posto si mette una seconda
rete che esamina il risultato e giudica se è credibile]{.pt-matita}.

`````{tab} Elementare

Un classificatore guarda la foto di un gatto e dice "gatto". Un modello
generativo fa un lavoro diverso: parte da una manciata di numeri casuali e
*disegna* la foto di un gatto che non è mai esistito, che nessuna macchina
fotografica ha mai ripreso. Non ha imparato a mettere un'etichetta: ha
imparato com'è fatta una foto di gatto, e per questo può produrne di nuove
senza fine.

I numeri casuali sono il suo materiale di partenza: di solito un centinaio,
estratti a sorte, quasi tutti piccoli e vicini allo zero e ogni tanto qualcuno
più grande. Quando l'addestramento è finito la rete non
cambia più, e quei numeri sono l'unica cosa che distingue una richiesta
dall'altra: con numeri diversi in ingresso si ottengono gatti diversi in
uscita.

Anche quando si chiede un gatto nuovo alla rete già addestrata, i numeri vanno
estratti a sorte nello stesso modo. Durante l'addestramento, infatti, la rete
riceve solo manciate estratte così, e impara a disegnare gatti credibili nella
zona in cui quelle manciate cadono. Una manciata scelta a mano, con numeri
tutti grandi o con la sequenza 1, 2, 3…, cade quindi quasi sempre in una zona
in cui la rete non è mai stata, e l'immagine che ne esce non ha nessuna ragione
di somigliare a un gatto.

`````

`````{tab} Superiore

Un modello discriminativo apprende la probabilità condizionata
$p(y \mid \mathbf{x})$ di un'etichetta $y$ dato l'input $\mathbf{x}$. Un
modello generativo apprende, in modo esplicito o implicito, la
distribuzione dei dati $p_{\text{dati}}(\mathbf{x})$, così da poterne
campionare esempi nuovi. Una GAN la apprende in modo *implicito*: non stima
una densità in forma chiusa, ma costruisce un campionatore $G(\mathbf{z})$.
Il campionatore trasforma un rumore semplice $\mathbf{z} \sim p_z$, tipicamente
gaussiano, in campioni che l'addestramento spinge a diventare indistinguibili
da quelli reali. La distribuzione da cui provengono questi campioni si indica
con $p_G$.

Nella fase di generazione, $\mathbf{z}$ si estrae dalla stessa distribuzione
$p_z$ usata durante l'addestramento, poiché $G$ è stato addestrato soltanto
nelle regioni a cui $p_z$ assegna una probabilità non trascurabile. Quando
$p_z$ è la normale standard in $L$ dimensioni, con $L$ grande, la massa di
probabilità si concentra quasi tutta nel guscio
$\lVert\mathbf{z}\rVert \approx \sqrt{L}$, il cui spessore è dell'ordine di
uno. Ne segue che un $\mathbf{z}$ scelto a mano con norma molto diversa, ad
esempio con le componenti $1, 2, \dots, L$, cade in una regione in cui
l'uscita non è controllata.

`````

## Due reti in competizione

Una GAN è formata da due reti, che si addestrano l'una contro l'altra: il
generatore produce dati e il discriminatore li giudica. Questo duello è già
comparso due volte. Nei {doc}`codec neurali </Audio/codec-neurali>` un
discriminatore costringe il decoder a produrre audio che suoni vero; nel
vocoder HiFi-GAN della {doc}`sintesi vocale </SpeechRecognition/sintesi-vocale>`
i discriminatori sono parecchi, e ciascuno esamina l'onda in modo diverso.
Per capire a quali condizioni un duello del genere funziona, bisogna guardarlo
da vicino.

`````{tab} Elementare

Un **falsario** dipinge quadri contraffatti, e un **esperto d'arte** deve dire
quali quadri sono autentici e quali falsi. All'inizio il falsario è maldestro,
e l'esperto lo smaschera senza sforzo. Ogni volta che viene scoperto, però, il
falsario impara qualcosa e migliora; l'esperto, che si trova davanti falsi
sempre più raffinati, affina a sua volta il proprio occhio. I due si
perfezionano a vicenda, come in una corsa agli armamenti. Se la corsa arriva
fino in fondo, i falsi diventano così buoni che nemmeno l'esperto riesce più a
distinguerli. Il **generatore** è il falsario, il **discriminatore** è
l'esperto.

Resta una domanda decisiva: quando viene smascherato, *che cosa* impara il
falsario? Se l'esperto si limitasse a dire "falso", il falsario saprebbe di
aver sbagliato ma non saprebbe dove. Sarebbe come uno studente a cui il
professore scrive soltanto "no" in fondo al compito, invece di sottolineargli
le righe da rifare.

[L'esperto di questa storia è un professore che sottolinea]{.pt-matita}. Non
dice "falso", ma "falso, e soprattutto per via di *questo* qui", e
indica col dito, punto per punto del quadro, in quale direzione il falsario
deve correggerlo. La {doc}`sezione sull'addestramento avversario
</GAN/come-funziona>` spiega come ci riesce, e perché per farlo debba essere
una rete e non una persona.

`````

`````{tab} Superiore

Le due reti hanno ruoli antagonisti. Il **generatore** $G$ trasforma un vettore
di rumore $\mathbf{z}$ in un campione sintetico $G(\mathbf{z})$. Il
**discriminatore** $D$ riceve un'immagine e restituisce $D(\cdot) \in [0,1]$,
la probabilità stimata che l'immagine sia reale. Si addestrano *insieme*, ma
con obiettivi opposti: $D$ cerca di assegnare $1$ ai dati veri e $0$ ai falsi,
mentre $G$ cerca di ottenere da $D$ il valore $1$ per i propri falsi. [Il
segnale che smaschera il falso, propagato all'indietro attraverso $D$, è lo
stesso che insegna a $G$ come migliorarlo]{.pt-matita}. È questa condivisione a
legare l'addestramento delle due reti in un unico ciclo di feedback.

Il punto centrale del meccanismo è questo segnale, che va distinto dal
verdetto, cioè dalla probabilità che il discriminatore restituisce. Ciò che
risale da $D$ verso $G$ è il gradiente della loss del generatore rispetto
al dato generato $\tilde{\mathbf{x}} = G(\mathbf{z})$, cioè
$\partial \mathcal{L}_G / \partial \tilde{\mathbf{x}}$. Il gradiente è un
vettore, con una componente per ogni numero del dato, e indica in quale verso
spostare ciascuna di queste componenti perché il verdetto cambi. Il verdetto
è un solo numero, mentre il gradiente indica una direzione.
L'esistenza del gradiente richiede che $D$ sia derivabile rispetto al proprio
ingresso; la {doc}`sezione sull'addestramento avversario </GAN/come-funziona>`
riprende il punto con la regola della catena.

`````

La {numref}`fig-gan-gioco` riassume lo schema complessivo del gioco.

```{figure} ../figures/gan-gioco-avversario.svg
:name: fig-gan-gioco
:alt: Del rumore casuale entra nel generatore che produce un'immagine falsa; questa e un'immagine reale dal dataset entrano nel discriminatore che emette un verdetto vero o falso; una freccia di feedback in basso torna indietro e addestra sia il generatore sia il discriminatore.
:width: 90%

Il gioco avversario. Il generatore trasforma numeri casuali in un'immagine
falsa; il discriminatore riceve immagini di tutti e due i tipi, una per volta,
e su ciascuna emette un verdetto. Da come è arrivato al verdetto si ricava una
correzione, che torna indietro a tutte e due le reti: al discriminatore serve
per sbagliare di meno, al generatore per farlo sbagliare di più. La correzione
è molto più ricca del semplice verdetto, come spiega la sezione
sull'addestramento avversario.
```

## Il gioco a somma zero

Generatore e discriminatore giocano l'uno *contro* l'altro, e ogni guadagno
dell'uno è una perdita dell'altro. In teoria dei giochi una situazione del
genere si chiama gioco a somma zero, e si descrive con una sola **funzione di
valore** $V(D,G)$: il discriminatore cerca di renderla il più alta possibile,
il generatore il più bassa possibile.

`````{tab} Elementare

Il gioco somiglia a un tiro alla fune: il discriminatore tira da una parte,
per avere sempre ragione, e il generatore tira dall'altra, per ingannarlo; la
corda è una sola. Il paragone però vale solo fin qui. In
un tiro alla fune, quando nessuno dei due si sposta più, non sta succedendo
niente; fra falsario ed esperto, invece, il pareggio è proprio il traguardo.

Il pareggio arriva quando il falsario è diventato bravissimo. Se i suoi quadri
sono indistinguibili da quelli veri, l'esperto non ha più alcun indizio su cui
basarsi: davanti a qualunque quadro può solo tirare a indovinare, come a
testa o croce, e indovina una volta su due. [Quel 50% è il massimo che
chiunque possa ottenere quando non c'è più niente da vedere]{.pt-matita}, e
non il segno di un esperto che si è arreso.

Perché la corsa dovrebbe finire *così*, e non con l'esperto che vince sempre e
il falsario che resta maldestro? Il motivo è che l'esperto, quando
boccia un quadro, dice anche dove ha visto il falso: finché fra falsi e quadri
veri resta una differenza da vedere, il falsario ha un modo per correggersi.
Questa correzione lo porta verso i quadri veri, e non verso un quadro
qualunque. Il merito è di un dettaglio dell'allenamento dell'esperto: ogni
volta che tocca a lui, esamina anche dei quadri autentici, e su quelli viene
corretto. È attraverso l'esperto, quindi, che la realtà entra nel gioco. La
corsa si ferma solo quando non resta più nessuna differenza da vedere,
cioè al pareggio.

Questo pareggio è delicato, e si può rompere in due modi. Nel primo
l'esperto prende troppo vantaggio, e il falsario non riesce più a stargli
dietro. Nel secondo il falsario trova un quadro che inganna sempre l'esperto, e
da quel momento dipinge solo quello: l'inganno riesce, ma la varietà
sparisce. Sono problemi concreti, che la {doc}`sezione sull'addestramento
avversario </GAN/come-funziona>` riprende uno per uno.

`````

`````{tab} Superiore

Goodfellow e colleghi {cite}`goodfellow2014generative` formulano
l'addestramento come un problema minimax sulla funzione di valore $V(D,G)$:

$$
\min_{G}\ \max_{D}\ V(D,G) =
\mathbb{E}_{\mathbf{x}\sim p_{\text{dati}}}\!\big[\log D(\mathbf{x})\big]
+ \mathbb{E}_{\mathbf{z}\sim p_z}\!\big[\log\big(1 - D(G(\mathbf{z}))\big)\big].
$$

Qui $\mathbf{x}\sim p_{\text{dati}}$ è un campione reale, $\mathbf{z}\sim p_z$
è il rumore in ingresso a $G$ e $D(\mathbf{x})$ è la probabilità stimata che
l'input sia autentico. Il primo termine è l'unico in cui compaiono i dati:
$p_{\text{dati}}$ entra nel gioco attraverso $D$, e $G$ la vede soltanto di
riflesso. Il discriminatore *massimizza* $V$, assegnando probabilità alta ai
campioni veri e bassa ai falsi $G(\mathbf{z})$; il generatore *minimizza* il
secondo termine, cioè spinge $D(G(\mathbf{z}))$ verso $1$.

All'ottimo teorico si ha $p_G=p_{\text{dati}}$ e $D(\mathbf{x})=\tfrac{1}{2}$
sul supporto dei dati: [il discriminatore non sa più decidere]{.pt-matita}. In
pratica questo equilibrio è delicato, e le difficoltà ricorrenti sono due:
l'instabilità dell'addestramento e il **mode collapse**, in cui il generatore
copre soltanto pochi modi dei dati e, al limite, produce sempre la stessa
immagine. La sezione sull'addestramento avversario le riprende una per una.

`````

## Perché ce ne importa

Le GAN hanno spostato il confine di ciò che una macchina è in grado di
*fabbricare*. Da questa idea nascono i volti fotorealistici di persone che non
esistono: la famiglia StyleGAN di NVIDIA {cite}`karras2019style` è alla base di
siti come *This Person Does Not Exist*, dove a ogni ricarica della pagina
compare un volto sintetico che, a un primo sguardo, non si distingue da una
fotografia. Dalla stessa idea vengono anche i **deepfake**, cioè volti
sostituiti nei video, con tutti i rischi che comportano: la disinformazione, e
l'uso del volto di una persona senza il suo consenso. Infine c'è l'arte
generata: nel 2018 Christie's ha battuto all'asta un ritratto prodotto da una
GAN. L'episodio, e la questione di chi ne sia l'autore, tornano nella
{doc}`sezione sulle applicazioni
</GAN/applicazioni-evoluzioni>`.

Le GAN sono quindi uno strumento potente e ambivalente. Le stesse reti che
fabbricano falsi convincenti possono anche produrre dataset, cioè le raccolte
di esempi su cui si addestrano le altre reti, restaurare immagini e perfino
proporre molecole nuove, descritte come grafi (atomi collegati dai loro
legami).

## Il duello, e quello che ne è nato

Dall'intuizione si passa al meccanismo. La {doc}`sezione sull'addestramento
avversario </GAN/come-funziona>` descrive che cosa entra in ciascuna delle due
reti e che cosa ne esce, che cosa ciascuna restituisce all'altra, e come
entrambe ricavano dalla funzione di valore la propria loss, cioè la misura del
proprio errore. La stessa sezione scrive riga per riga in PyTorch il ciclo di
addestramento a turni, e ne discute le insidie: il duello che non si
stabilizza e il *mode collapse*. In questo secondo caso il generatore copre
soltanto pochi modi dei dati, cioè poche delle zone in cui i dati si
addensano, e al limite rifà all'infinito un solo campione capace di ingannare
il discriminatore.

Da qui nascono due domande, a cui risponde ancora quella sezione. La prima è
come si misura se una GAN sta funzionando, dato che la sua loss non lo dice: si
usano l'Inception Score e soprattutto il FID, che giudicano un insieme di
immagini invece di una sola. La seconda è come si rende stabile il duello:
cambiando la distanza che il gioco minimizza (la Wasserstein GAN), vincolando
il discriminatore (il gradient penalty, la normalizzazione spettrale), oppure
cambiando le regole dell'addestramento.

Infine la {doc}`sezione sulle evoluzioni </GAN/applicazioni-evoluzioni>`
racconta le varianti che hanno segnato la storia delle GAN, dalla DCGAN alle
GAN condizionali fino a StyleGAN e ai suoi successori, e si chiude con il
passaggio di testimone ai modelli di diffusione. Questi modelli generano in un
altro modo: usano una sola rete, addestrata a togliere il rumore da
un'immagine, e producono un'immagine nuova partendo da rumore puro, che la rete
ripulisce un passo alla volta. È la famiglia che dal 2021 ha tolto alle GAN il
primato, e ha un {doc}`capitolo tutto suo </ModelliDiffusione/overview>`.

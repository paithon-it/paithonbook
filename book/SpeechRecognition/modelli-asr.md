---
titolo_ricerca: "Modelli ASR: CTC, RNN-T e Whisper nel dettaglio"
descrizione: "Come un modello trasforma l'audio in parole: il problema
  dell'allineamento, CTC, trasduttore neurale, Whisper, decodifica e Word Error
  Rate."
---
# I modelli di riconoscimento

Quando pronunci la parola «casa», il microfono del telefono non registra
quattro lettere, ma circa sedicimila numeri al secondo. Ciascun numero è un
campione, cioè la pressione dell'aria misurata in un certo istante.
Sedicimila campioni al secondo sono la frequenza abituale per la voce, e
la sezione {doc}`Dal suono alle feature
</Audio/dal-suono-alle-feature>` la ricava dal teorema di Nyquist: bastano per
registrare tutte le frequenze che servono per capire una persona che parla,
mentre per la musica ne occorre quasi il triplo.

Il riconoscimento vocale automatico (*Automatic Speech Recognition*, ASR) ha
il compito di trasformare questa sequenza di campioni in una sequenza di
caratteri. La difficoltà sta nella sproporzione fra le due: in ingresso
arrivano sedicimila numeri al secondo, in uscita si scrivono una quindicina di
caratteri al secondo, e nessuno indica quale tratto di suono corrisponda a
quale lettera. È il problema dell'allineamento, e per decenni ha condizionato
il modo di costruire questi modelli.

## Il problema dell'allineamento

Prima di arrivare alla rete, il segnale viene trasformato in uno
spettrogramma. Lo si divide in finestre di circa 25 millesimi di secondo, una
nuova ogni 10, e per ciascuna si misura quanta energia c'è a ogni frequenza,
cioè a ogni altezza sonora. Sono le finestre di Hann del capitolo
sull'audio: hanno i bordi sfumati, e ciascuna si sovrappone in parte alla
successiva, perché ne comincia una nuova prima che la precedente sia finita.
Ogni finestra è un *frame*, come
in {doc}`Speech Recognition </SpeechRecognition/overview>`, e un secondo di
parlato ne contiene un centinaio.

Lo spettrogramma riduce la sproporzione, ma non la elimina: restano cento
frame al secondo contro quei quindici caratteri, e resta da stabilire quale
frame corrisponda a quale lettera.

`````{tab} Elementare
Stai sottotitolando un video a orecchio, senza conoscere i tempi delle
battute. C'è chi parla lento e chi parla veloce; una vocale tenuta a lungo
(«caaasa») occupa molti fotogrammi, ma resta una sola lettera; fra una parola
e l'altra ci sono pause e respiri, che non vanno scritti. Sai *che cosa* è
stato detto, ma non *quando* comincia e quando finisce ciascun suono. Questo
è il problema dell'allineamento: abbinare i tanti pezzetti di audio ai pochi
caratteri del testo.

Sai però già una cosa: audio e testo procedono nello stesso verso. Il video
scorre, il testo scorre con lui, e il suono che viene prima si scrive prima.
Un passaggio pronunciato in modo confuso puoi riascoltarlo tutte le volte che
vuoi, ma nel testo una lettera non scavalca mai quella che la precede.

I tempi si potrebbero anche segnare a mano, con il cronometro, suono per
suono. Per un video si può fare, ma nessuno lo farà mai per milioni di ore di
registrazioni. Restano le due cose facili da ottenere, la registrazione e la
sua trascrizione, e [i tempi vanno ricavati da quelle due soltanto, senza
altro aiuto]{.pt-matita}.
`````

`````{tab} Superiore
Consideriamo un ingresso $\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ di
$T$ frame e una sequenza obiettivo (*target*) $y = (y_1, \dots, y_U)$ di $U$
token (caratteri o sotto-parole). Questa sequenza è la trascrizione $W$ di
{doc}`Speech Recognition </SpeechRecognition/overview>`, vista qui come
sequenza di simboli. Con $T \gg U$, l'allineamento fra le due sequenze è
**monotono** (l'audio procede in avanti come il testo) ma sconosciuto, perché
non disponiamo di etichette frame per frame. Segmentare a mano milioni di ore
di audio, indicando per ogni tratto «da qui a qui c'è una a», è impraticabile.
[Serve quindi un modello che impari l'allineamento dalla sola coppia (audio,
trascrizione)]{.pt-matita}.
`````

## CTC: imparare ad allineare da soli

La svolta arriva nel 2006 con un'idea di Alex Graves e colleghi: aggiungere
all'alfabeto un simbolo speciale, il «vuoto» (*blank*, $\varnothing$), che
significa «in questo punto non scrivo nessun carattere». Il vuoto ha due
funzioni: occupa i punti in cui non si pronuncia niente, come i silenzi e i
respiri, e separa due lettere uguali consecutive, che altrimenti si
fonderebbero in una sola. Il metodo si chiama *Connectionist Temporal
Classification*, in sigla **CTC** {cite}`graves2006connectionist`.

Per ogni frame la rete emette una *distribuzione di probabilità*
sull'alfabeto esteso con il vuoto, $p_t(\cdot \mid \mathbf{X})$, invece di
scegliere un simbolo solo: assegna a ogni simbolo un numero fra zero e uno, e
i numeri di tutti i simboli sommano a uno. È come distribuire fra i simboli
cento punti di fiducia, dieci alla «A», due alla «B» e così via, finché non
sono esauriti, senza lasciare escluso nessun simbolo.

Nella {numref}`fig-ctc-allineamento` è disegnato, per ogni frame, il simbolo
più probabile. Una **regola di collasso** ripulisce poi la sequenza in due
passi: prima unisce i caratteri uguali consecutivi, poi elimina i vuoti.

```{figure} ../figures/ctc-collassa.svg
:name: fig-ctc-allineamento
:alt: Sette frame acustici, ciascuno etichettato con un simbolo, nell'ordine P A A L vuoto L A. Il primo passo unisce i simboli uguali consecutivi, quindi le due A diventano una; il secondo passo toglie il simbolo vuoto. Resta PALLA. In basso, la controprova: invertendo l'ordine dei due passi, tolto per primo il vuoto non separa più le due L, il passo di fusione le unisce, ed esce PALA invece di PALLA.
:width: 90%

Il meccanismo della CTC, un passo alla volta. Per ogni frame è disegnato il
simbolo più probabile, e fra i candidati c'è anche il «vuoto» ∅; poi si
uniscono i ripetuti consecutivi, e solo dopo si tolgono i vuoti. L'ordine è
essenziale: invertendolo la doppia «L» si perde, e il ∅ esiste per impedirlo. I
frame disegnati sono sette perché ci stiano: per una parola come «palla» ne
servirebbero una cinquantina, uno ogni dieci millesimi di secondo.
```

`````{tab} Elementare
Esistono molti modi di etichettare i frame che danno la stessa parola. Per
«PALLA» va bene `P A A L ∅ L A`, ma va bene anche `P P A L ∅ L A`: in
entrambi i casi, dopo aver unito i doppioni e tolto i vuoti, resta `PALLA`.
Ciascuna di queste etichettature dice quale pezzo di suono va con quale
lettera, e per questo si chiama **allineamento**.

Ogni allineamento ha una sua probabilità, che dice quanto la rete ci crede.
Si ottiene moltiplicando fra loro i voti che la rete ha dato ai sette simboli
di quella riga (i voti sono i punti di fiducia, scritti come percentuali). Si
moltiplica perché la rete vota ogni frame senza guardare che cosa ha votato
negli altri: sono sette giudizi che non tengono conto l'uno dell'altro, come
sette dadi tirati uno accanto all'altro, e la probabilità che escano tutti
come vogliamo è il prodotto delle sette probabilità. Questa indipendenza fra i
voti è una scelta di chi ha costruito la CTC.

Il prodotto di sette voti è un numero piccolo. Supponiamo che il primo
allineamento valga il 3% e il secondo il 2% (sono numeri inventati per
l'esempio). Tutti e due, una volta ripuliti, danno «PALLA», e per ora «PALLA»
vale il 5%, più di ciascun allineamento preso da solo. Il totale è ancora
provvisorio, perché esistono altri modi che danno «PALLA», e vanno sommati
anche quelli.

La CTC, dunque, non chiede alla rete di indovinare l'allineamento giusto.
Somma le probabilità di tutti gli allineamenti che danno la trascrizione
corretta, e l'addestramento chiede soltanto di far crescere quel totale. Come
spostare i voti per farlo crescere lo decide la rete.

Anche per una parola di cinque lettere gli allineamenti sono molti, e si
possono contare a mano. Il più corto mette una lettera per frame, più il
vuoto obbligatorio fra le due «L»: `P A L ∅ L A`, sei frame, e con sei frame
non ce n'è nessun altro. Con cinque frame, invece, non ce ne sta nessuno: la
parola giusta ha probabilità zero, e l'addestramento non ha niente da far
crescere. Per questo la CTC serve ad ascoltare e non a parlare. Nella sintesi
vocale si parte dal testo, che è corto, e si deve arrivare al suono, che è
lungo, mentre la CTC sa soltanto accorciare.

I frame che devono bastare sono quelli su cui la rete vota, che possono essere
meno di quelli dell'audio. Se prima di votare la rete ne riassume otto in uno,
dei cento frame di un secondo restano dodici voti e mezzo: sono meno delle
lettere che una persona che parla svelta pronuncia in un secondo, e la sua
frase non ci sta. Se invece delle lettere singole si scrivono pezzi di
parola, i voti tornano a bastare.

Torniamo a contare gli allineamenti di «PALLA». Con sette frame, il settimo
frame si può usare in due modi. Il primo è
allungare uno dei sei simboli della riga, tenendolo per due frame: sei simboli
danno sei modi (`P P A L ∅ L A`, `P A A L ∅ L A`, …). Il secondo è aggiungere
un vuoto in un punto dove non ce n'è già uno (all'inizio, alla fine o fra due
lettere attaccate), e i punti di questo tipo sono cinque. Aggiungerlo accanto
al vuoto che c'è già vorrebbe dire allungare quel vuoto, un caso già contato.
In tutto, sei più cinque fa undici modi.

Con cinquanta frame, che sono quelli che «palla» occupa davvero, i modi
diventano quasi ventiquattro miliardi. A mano non si possono più contare: per
contarli serve la stessa tabella con cui si sommano le loro probabilità.

Sommarli tutti sembra un lavoro impossibile, e invece si fa in fretta, perché i
modi si somigliano fra loro. Prendine due che sono identici nei primi tre frame
e si separano al quarto: il calcolo dei primi tre frame è lo stesso per tutti e
due, e basta farlo una volta sola e poi riusarlo. Se si raggruppano i modi che
condividono l'inizio, il lavoro si riduce a riempire una tabella con cinquanta
colonne, una per frame, e tante righe quanti sono i simboli di «palla» scritta
con i vuoti dentro e ai lati, `∅P∅A∅L∅L∅A∅`: undici righe, per
cinquecentocinquanta caselle in tutto.

Il risparmio è lo stesso del navigatore di Viterbi di
{doc}`POS tagging ed entità </NaturalLanguageProcessing/etichettare-sequenze>`,
con una differenza che conterà nella decodifica: là in ogni casella
sopravviveva soltanto il cammino migliore, qui si sommano tutti i cammini.

Questo modo di votare ha però un limite: [la rete vota un frame alla volta, e
dà ogni voto guardando soltanto il suono]{.pt-matita}, senza mai rileggere le
lettere già scritte. Non sa, per esempio, che in italiano dopo «c-a-n» viene
molto più facilmente una «e» che una «q». A questa mancanza dovrà rimediare
un'altra parte del sistema, il modello di linguaggio.
`````

`````{tab} Superiore
La probabilità di una trascrizione $y$ è la somma su tutti i percorsi $\pi$ a
livello di frame che, dopo il collasso, la producono:

$$
p(y \mid \mathbf{X}) = \sum_{\pi \,\in\, \mathcal{B}^{-1}(y)}
\prod_{t=1}^{T} p_t(\pi_t \mid \mathbf{X}),
$$

dove $\pi = (\pi_1, \dots, \pi_T)$ è un allineamento a livello di frame,
$p_t(\pi_t \mid \mathbf{X})$ è la probabilità che la rete assegna al simbolo
$\pi_t$ nel frame $t$, e $\mathcal{B}$ è la funzione di collasso. Si noti che
qui $T$ è il numero di posizioni su cui la rete emette una distribuzione: se
l'encoder sottocampiona l'asse del tempo, come accade di solito, le posizioni
sono meno dei frame in ingresso, e tutto ciò che segue si riferisce a esse.

Il numero dei termini della somma si ricava dalla stessa formula, ponendo
tutte le $p_t$ uguali a uno: per `PALLA` i termini sono undici sui sette frame
della figura, mille e uno su dieci frame e quasi ventiquattro miliardi sui
cinquanta frame che quella parola occupa davvero. La somma si calcola
comunque in tempo $O(T \cdot U)$, lineare nella lunghezza dell'audio a
trascrizione fissata, per programmazione dinamica sul reticolo della
trascrizione estesa
$y' = (\varnothing, y_1, \varnothing, y_2, \dots, y_U, \varnothing)$, di
lunghezza $2U+1$. Sia $\alpha_t(s)$ la probabilità totale dei prefissi di
percorso di lunghezza $t$ che terminano in $y'_s$ e che, dopo il collasso,
danno il prefisso di $y$ contenuto in $y'_{1:s}$. Si parte da
$\alpha_1(1) = p_1(\varnothing \mid \mathbf{X})$,
$\alpha_1(2) = p_1(y_1 \mid \mathbf{X})$ e zero altrove, e si procede con

$$
\alpha_t(s) = \Big(\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \mathbb{1}\big[y'_s \neq \varnothing,\ y'_s \neq y'_{s-2}\big]\,\alpha_{t-1}(s-2)\Big)\, p_t(y'_s \mid \mathbf{X}),
$$

dove il terzo addendo corrisponde al salto che scavalca un vuoto, vietato fra
due simboli uguali. Alla fine si ha
$p(y \mid \mathbf{X}) = \alpha_T(2U+1) + \alpha_T(2U)$, perché il percorso può
terminare sull'ultimo vuoto o sull'ultima lettera.

Si tratta della ricorsione *forward* degli HMM di {doc}`POS tagging ed
entità </NaturalLanguageProcessing/etichettare-sequenze>`, con la somma al
posto del massimo di Viterbi. La ricorsione gemella all'indietro, $\beta_t(s)$,
nell'articolo include anch'essa la probabilità al frame $t$. Con
$\alpha_t(s)\beta_t(s)/p_t(y'_s \mid \mathbf{X})$ si calcola la massa dei
percorsi che passano per $(t, s)$, e da questa il gradiente rispetto a ogni
uscita $p_t(k \mid \mathbf{X})$ {cite}`graves2006connectionist`. Su mille frame
un prodotto di probabilità scende sotto il più piccolo numero rappresentabile
nel formato in virgola mobile, e per questo la ricorsione si calcola sui
logaritmi, oppure riscalando ogni colonna come nell'articolo. L'addestramento
minimizza $\mathcal{L} = -\log p(y \mid \mathbf{X})$.

La CTC ha due limiti strutturali. Il primo è una conseguenza diretta della
formula: la CTC emette un solo simbolo per posizione, quindi le posizioni
devono bastare a scrivere tutta la trascrizione. La soglia è $T \ge U + r$,
dove $r$ è il numero di coppie di simboli uguali consecutivi in $y$: ciascuna
coppia richiede in mezzo un vuoto che separi i due simboli. Sotto questa
soglia $\mathcal{B}^{-1}(y)$ è l'insieme vuoto, $p(y \mid \mathbf{X}) = 0$ e
la loss vale $+\infty$. In PyTorch `ctc_loss` restituisce proprio `inf`, e
l'opzione `zero_infinity=True` azzera queste loss e i loro gradienti, che
altrimenti comprometterebbero l'addestramento. La parola `PALLA` ha $U = 5$
e $r = 1$: in cinque posizioni non si può scrivere, in sei si scrive in un
modo solo (`P A L ∅ L A`), e da lì in poi i modi si moltiplicano.

Poiché $T$ è la lunghezza dopo il sottocampionamento, il vincolo condiziona la
scelta dell'unità di uscita. Con un encoder che riduce l'asse del tempo di un
fattore $8$, le posizioni sono $12{,}5$ al secondo, meno dei caratteri di un
parlato svelto; con un'unità più lunga, la sotto-parola, il vincolo torna a
essere soddisfatto con margine. Per la stessa ragione il metodo serve
all'ascolto e non alla sintesi vocale, dove il testo in ingresso è più corto
del suono in uscita {cite}`graves2012sequence`.

Il secondo limite, il più citato, è un'ipotesi che la formula presuppone senza
dedurla, e che l'articolo del 2006 dichiara {cite}`graves2006connectionist`. Il
prodotto $\prod_t p_t(\pi_t \mid \mathbf{X})$ si può scrivere solo perché le
uscite nei diversi frame sono condizionatamente indipendenti, e lo garantisce
un vincolo di architettura: l'assenza di connessioni di ritorno dallo strato di
uscita a sé stesso. Di conseguenza nel prodotto non compare nessun fattore
della forma $p(y_u \mid y_{<u})$, e togliere quel vincolo è la modifica che
porta al trasduttore. [La CTC non modella le dipendenze fra i caratteri in
uscita]{.pt-matita}, perché nella sua formula non c'è un posto in cui
inserirle.

Una conseguenza dell'addestramento si osserva appena si esaminano le uscite
della rete addestrata: la rete concentra ogni simbolo su un frame, o su pochi
frame, e assegna il vuoto a quasi tutti gli altri, così che le sue uscite
formano una sequenza di picchi separati da vuoti
{cite}`graves2006connectionist`. La CTC indica in che ordine vengono i simboli
e, approssimativamente, dove cadono, ma non quanto durano. Per le durate dei
fonemi serve un allineatore forzato, come quello di FastSpeech 2, descritto
nella sezione {doc}`La voce sintetica </SpeechRecognition/sintesi-vocale>`.
`````

Il reticolo su cui si calcola la somma degli allineamenti, cioè la tabella con
una colonna per frame e una riga per simbolo, è disegnato nella
{numref}`fig-reticolo-ctc` per i sette frame della parola d'esempio.

```{figure} ../figures/reticolo-ctc.svg
:name: fig-reticolo-ctc
:alt: "Reticolo della CTC per la parola PALLA su sette frame. Le undici righe sono la trascrizione estesa con un vuoto prima, uno dopo e uno fra ogni coppia di lettere; le sette colonne sono i frame. Le mosse sono tre: restare sulla stessa riga, scendere di una, e dalle righe delle lettere scendere di due scavalcando il vuoto in mezzo. Il salto è vietato fra le due L, ed è segnato con una croce: senza il vuoto in mezzo le due elle si fonderebbero. Un cammino evidenziato, P A A L vuoto L A, arriva in fondo e collassa in PALLA."
:width: 96%

Le righe sono «palla» con i vuoti dentro e ai lati, le colonne i frame. Da
ogni casella si può restare dove si è, scendere di una riga o scenderne due
scavalcando un vuoto, e il salto è l'unico passo che ha un divieto; fra le
due «L» il vuoto va attraversato, o le due lettere si fondono. Ogni cammino
che arriva in fondo è un allineamento, e la somma di tutti si fa riempiendo
le caselle una volta sola invece di seguire i cammini uno per uno.
```

Alla CTC non importa da dove provengano le distribuzioni su cui lavora, e per
questo la si applica spesso sopra reti addestrate per altri scopi.
Ne sono un esempio wav2vec 2.0 e HuBERT, i modelli di
{doc}`Imparare dal suono senza etichette
</Audio/rappresentazioni-auto-supervisionate>`, che imparano com'è fatto il
parlato da decine di migliaia di ore di audio senza trascrizione
{cite}`baevski2020wav2vec,hsu2021hubert`. Per farli trascrivere si aggiunge in
cima uno strato che emette una distribuzione per posizione, e lo si addestra
con la stessa loss CTC su poche ore di audio trascritto, a volte dieci minuti,
aggiornando insieme a lui anche il Transformer del modello pre-addestrato.

Anche così valgono tutte le condizioni della CTC. Il vincolo sulla lunghezza
si applica alle posizioni del modello pre-addestrato, una ogni venti millesimi
di secondo, e i caratteri in uscita restano indipendenti fra loro: è una
mancanza che si colma con il modello di linguaggio.

## Dalla rete alla frase: la decodifica

Addestrare un modello CTC e fargli produrre una trascrizione sono due
operazioni distinte. Il passaggio dalle distribuzioni di ogni frame alla
frase scritta si chiama **decodifica** (*decoding*), e le due strade più ovvie
per compierlo, cercare il percorso più probabile o la trascrizione più
probabile, non portano allo stesso risultato.

La strada più semplice prende, frame per frame, il simbolo più probabile, e poi
collassa la sequenza. Si chiama decodifica del **percorso migliore** (*best
path*): richiede un tempo lineare nel numero di frame, ed è quella usata in
quasi tutto il codice di esempio. Trova però il percorso più probabile, e non
la trascrizione più probabile: in generale le due cose non coincidono.

`````{tab} Elementare

Prendiamo il caso più piccolo possibile: due frame soltanto e un alfabeto di
due simboli, il vuoto ∅ e la lettera «A». In ciascuno dei due frame la rete dà
il 60% al vuoto e il 40% alla «A». I percorsi possibili sono quattro, e la
probabilità di ciascuno è il prodotto dei suoi due voti:

| percorso | probabilità | dopo la ripulitura |
|---|---|---|
| ∅ ∅ | 0,6 × 0,6 = 36% | (niente) |
| ∅ A | 0,6 × 0,4 = 24% | A |
| A ∅ | 0,4 × 0,6 = 24% | A |
| A A | 0,4 × 0,4 = 16% | A (le due si fondono) |

Il percorso più probabile è `∅ ∅`, con il 36%, e non scrive niente. La lettera
«A», però, esce da tre percorsi diversi, che insieme fanno 24 + 24 + 16 = 64%,
quasi il doppio. [Prendendo il percorso migliore avremmo trascritto il
silenzio; sommando i percorsi, come fa la CTC, otteniamo «A»]{.pt-matita}.

Lo stesso accade anche fuori dagli esempi costruiti ad arte. Quando una
trascrizione è sostenuta da molti percorsi mediocri e un'altra da un solo
percorso in cui la rete ha molta fiducia, può vincere la prima; e il caso è
frequente, perché i percorsi che danno la stessa parola sono miliardi, come si
è visto contandoli per «palla».

`````

`````{tab} Superiore

Il *best path* massimizza la probabilità del singolo allineamento,

$$
\pi^{*} = \arg\max_{\pi} \prod_{t=1}^{T} p_t(\pi_t \mid \mathbf{X}),
\qquad \hat{y} = \mathcal{B}(\pi^{*}),
$$

mentre l'addestramento massimizza $p(y \mid \mathbf{X})$ della trascrizione
corretta, cioè la somma su $\mathcal{B}^{-1}(y)$, e la trascrizione da cercare
è quindi $\arg\max_y p(y \mid \mathbf{X})$. Le due quantità sono diverse
perché $\mathcal{B}$ non è iniettiva: [molti
percorsi collassano nella stessa etichettatura, e la loro massa complessiva
può superare la probabilità del singolo percorso migliore]{.pt-matita}. Il
controesempio minimo ha $T = 2$ e alfabeto $\{\varnothing, \texttt{A}\}$, con
$p_t(\varnothing) = 0{,}6$ in entrambi i frame: il percorso migliore è
$\varnothing\varnothing$, con probabilità $0{,}36$, mentre l'etichettatura `A`
raccoglie i tre percorsi restanti e vale
$0{,}24 + 0{,}24 + 0{,}16 = 0{,}64$.

Graves e colleghi lo scrivono già nell'articolo del 2006
{cite}`graves2006connectionist`, nella sezione in cui costruiscono il
classificatore: per l’$\arg\max$ esatto «non conosciamo un algoritmo di
decodifica trattabile in generale». Al suo posto propongono due metodi
approssimati. Il primo è il *best path*, che si calcola facilmente ma non
garantisce di trovare l'etichettatura più probabile. Il secondo è la *prefix
search decoding*, che opera sui prefissi invece che sui percorsi e, se ha
tempo a sufficienza, trova davvero l'etichettatura più probabile.

Il tempo richiesto, però, aumenta in fretta, perché il numero di prefissi da
espandere cresce in modo esponenziale con la lunghezza dell'audio. Gli autori
osservano che, se la distribuzione in uscita è abbastanza concentrata, la
ricerca termina comunque in tempi ragionevoli; per il loro stesso esperimento,
tuttavia, servì un'euristica aggiuntiva (spezzare la sequenza nei punti in cui
il vuoto è molto probabile). Oggi si usa una versione limitata: una ricerca a
fascio sui prefissi, che ne mantiene aperti $k$ e scarta gli altri.

`````

La ricerca a fascio (*beam search*) è già comparsa in {doc}`Da frase a frase:
tradurre con le reti </NaturalLanguageProcessing/seq2seq-traduzione>`: invece
di decidere subito, a ogni passo si tengono le $k$ ipotesi più promettenti, e
si sceglie soltanto alla fine. Nella CTC l'idea è la stessa, ma con una
differenza che nasce dal problema degli allineamenti, perché qui molti percorsi
diversi danno la stessa parola. Nella traduzione le ipotesi sono in
competizione: due strade diverse corrispondono a due frasi diverse, e alla fine
ne resta una sola. Nella CTC, invece, due percorsi che dopo il collasso danno
lo stesso testo sono la stessa ipotesi, e i loro punteggi vanno sommati invece
di essere messi in concorrenza. Una ricerca a fascio che non ne tiene conto può
scartare la trascrizione giusta, come fa il percorso migliore.

Il caso dei due frame si può riprodurre in poche righe di codice, che
elencano i quattro percorsi e sommano le probabilità di quelli che danno lo
stesso testo: il percorso più votato vale 0,36 e non scrive niente, mentre la
lettera «A» vale 0,64.

```python
import itertools

VUOTO = "∅"
# i voti della rete: due frame, due simboli
voti = [{VUOTO: 0.6, "A": 0.4},
        {VUOTO: 0.6, "A": 0.4}]

def collassa(percorso):
    """Prima unisce i simboli uguali consecutivi, poi toglie i vuoti."""
    uniti = [s for i, s in enumerate(percorso)
             if i == 0 or s != percorso[i - 1]]
    return "".join(s for s in uniti if s != VUOTO)

def probabilita(percorso):
    p = 1.0
    for t, s in enumerate(percorso):
        p *= voti[t][s]
    return p

# tutte le trascrizioni, con la somma dei percorsi che le producono
totali = {}
for percorso in itertools.product(VUOTO + "A", repeat=len(voti)):
    testo = collassa(percorso)
    totali[testo] = totali.get(testo, 0.0) + probabilita(percorso)

# il percorso migliore: il simbolo più votato a ogni frame
migliore = tuple(max(v, key=v.get) for v in voti)

print("percorso migliore:", "".join(migliore),
      "->", repr(collassa(migliore)), round(probabilita(migliore), 3))
for testo, p in sorted(totali.items(), key=lambda kv: -kv[1]):
    print(f"  p(y = {testo!r}) = {p:.2f}")

# la promessa del testo, resa eseguibile
assert totali["A"] > totali[collassa(migliore)]
```

```text
percorso migliore: ∅∅ -> '' 0.36
  p(y = 'A') = 0.64
  p(y = '') = 0.36
```

Quando si dice che un sistema CTC «trascrive», si intende una ricerca a fascio
di questo tipo, che somma i percorsi, e non la scelta del simbolo più votato
in ogni frame.

## Ascoltare e attendere: i modelli con attenzione

La seconda famiglia di modelli non usa il vuoto, e divide il lavoro fra due
parti della stessa rete. L’*encoder* («codificatore») ascolta tutto l'audio e
lo riassume; il *decoder* scrive il testo un carattere alla volta, e sceglie
ciascun carattere in base a quelli già scritti. Per questo si dice che il
decoder procede in modo *autoregressivo*, cioè rileggendo ciò che ha già
scritto.

A ogni passo il decoder deve decidere quale tratto di audio guardare, e il
meccanismo con cui lo decide si chiama attenzione. Si ritrova qui
l'allineamento da cui siamo partiti, e anche in questo caso il modello lo
ricava dai dati. Rispetto alla CTC, però, c'è una differenza: la CTC è
obbligata ad avanzare frame per frame, mentre l'attenzione può dare peso a
qualunque punto dell'audio, più avanti o più indietro. L'allineamento diventa
così *morbido*: è una distribuzione di pesi sui frame, invece di un cammino
che li visita uno dopo l'altro.

L'architettura di riferimento è *Listen, Attend and Spell*
{cite}`chan2016listen`, e da questo nome viene l'espressione «ascoltare e
attendere»: «attendere» traduce l'inglese *attend*, che non significa
aspettare ma «fare attenzione a».

`````{tab} Elementare
Un interprete che traduce a discorso finito prima ascolta l’intera frase, poi
la ripete nell'altra lingua parola per parola. Mentre pronuncia ogni parola,
la sua attenzione torna al punto giusto di ciò che ha sentito. Il modello fa
lo stesso: scrive un carattere, torna a guardare la porzione di audio più
utile in quel momento, e scrive il carattere successivo.

L'interprete non riparte da zero a ogni parola, ma tiene il filo di quelle
appena dette: dopo «i bambini» dirà «giocano», non «gioca». Allo stesso modo il
modello rilegge ciò che ha già scritto. Durante l'addestramento ha imparato da
solo, senza che nessuno glielo insegnasse, come continuano le frasi della
lingua, e se ne serve quando il suono è confuso.

L'interprete ha però due limiti. Il primo è che, per cominciare, deve aver
ascoltato la frase fino in fondo: un modello di questo tipo non può scrivere
mentre una persona sta ancora parlando. Il secondo è che [niente gli
impedisce di guardare il punto sbagliato]{.pt-matita}. Può tornare su un
tratto di audio che ha già tradotto, oppure saltarne uno del tutto, e allora
ripete una sillaba o omette una parola; nei casi peggiori si blocca e ripete
la stessa cosa all'infinito. La CTC non ha questo difetto, perché avanza
frame per frame e non torna mai indietro.
`````

`````{tab} Superiore
Al passo $i$ il decoder costruisce un vettore di contesto come media pesata
degli stati dell'encoder $\mathbf{h}_j$. La formula è la stessa
dell'attenzione di Bahdanau vista nella traduzione automatica, con l'audio al
posto della frase sorgente:

$$
\mathbf{c}_i = \sum_{j=1}^{T_{\text{enc}}} \alpha_{ij}\,\mathbf{h}_j,
\qquad \sum_j \alpha_{ij} = 1,
$$

dove i pesi di attenzione $\alpha_{ij}$ indicano quanto lo stato $j$ pesa
nella produzione del token $i$-esimo, e $T_{\text{enc}} \le T$ è il numero di
stati dell'encoder. L'encoder, infatti, di solito sottocampiona l'asse
temporale (in LAS di un fattore 8), proprio per rendere trattabile
l'attenzione su sequenze lunghe. A differenza della CTC, il decoder condiziona
ogni token a quelli già emessi: modella cioè le dipendenze del testo in
uscita, e per questo contiene un modello di linguaggio implicito.

Il punto debole di questi modelli non è la lentezza della generazione
sequenziale. Nulla vincola $\alpha_{ij}$ ad avanzare al crescere di $i$: [la
CTC ha la monotonia per costruzione, l'attenzione la deve imparare]{.pt-matita},
e niente le impedisce di saltare una porzione di audio, di tornare su una già
trascritta o di restare ferma dove si trova. Da qui vengono le parole
mancanti, le sillabe ripetute e i cicli di ripetizione (*loop*), che si
ritrovano identici, con la stessa causa e in un compito diverso, nella
{doc}`sintesi vocale </SpeechRecognition/sintesi-vocale>`.

Un secondo difetto diventa importante appena si esce dal laboratorio. La somma
del vettore di contesto si estende a tutti gli stati dell'encoder, quindi il
primo token non può essere emesso prima dell'ultimo frame, e il modello non
può trascrivere mentre ascolta.
`````

Per questi modelli una tecnica di addestramento è stata importante quanto
un'architettura. **SpecAugment** {cite}`park2019specaugment` non modifica la
rete, ma altera l'ingresso, e lo altera sullo spettrogramma invece che sulla
forma d'onda. A ogni esempio azzera alcune bande di frequenza contigue e alcuni
tratti di frame contigui, e nella versione originale deforma anche leggermente
l'asse del tempo; le larghezze delle zone azzerate sono estratte a caso fino a
un valore massimo. Il modello impara così a trascrivere anche quando manca un
pezzo dello spettrogramma, come accade a un fonema coperto da un rumore o a una
banda di frequenze tagliata da un microfono.

Con questa alterazione dell'ingresso, e con la stessa architettura resa più
grande e addestrata più a lungo, LAS raggiunse il miglior risultato pubblicato
fino ad allora su LibriSpeech, la raccolta di audiolibri letti che fa da prova
d'esame comune. Secondo gli autori, la ragione è che i dati alterati
trasformano un problema di overfitting (la rete che impara a memoria gli
esempi) in un problema di underfitting (la rete che non riesce più ad
adattarsi a tutti gli esempi), e a quel punto una rete più grande torna a dare
risultati migliori.

Un anno dopo anche wav2vec 2.0 copre a tratti l'ingresso: maschera le proprie
rappresentazioni del suono, e della parte coperta fa un compito, indovinare
che cosa c'era sotto, invece che un disturbo da sopportare. Nella rifinitura
sull'audio trascritto gli autori applicano anche un mascheramento che
dichiarano simile a SpecAugment, e lì la parte coperta resta un disturbo.

## Il trasduttore neurale (RNN-T)

Messe a confronto, le due famiglie sembrano costringere a una scelta. La CTC
scorre l'audio in avanti e non torna mai indietro, ma non sa niente di ciò che
ha già scritto. Il decoder con attenzione sa bene che cosa ha già scritto, ma
prima di cominciare deve aver ascoltato tutto l'audio, e in più può perdere il
punto a cui era arrivato. [La scelta si evita con una terza famiglia, che tiene
insieme le due cose]{.pt-matita}: il **trasduttore neurale**, proposto nel 2012
da Alex Graves {cite}`graves2012sequence`, lo stesso autore che sei anni prima
aveva introdotto la CTC. Nei testi si trova sempre con la sigla RNN-T, in cui
le prime tre lettere indicano le {doc}`reti
ricorrenti </NaturalLanguageProcessing/modelli-sequenza>`, le reti che leggono
una sequenza un pezzo alla volta, tenendo memoria di ciò che hanno letto prima.

Il trasduttore, però, non è nato per rimediare ai difetti dei modelli con
attenzione, che allora non esistevano ancora: precede di tre anni *Listen,
Attend and Spell* (2015, presentato in conferenza l'anno dopo) e di due anni
il primo riconoscitore con attenzione. È nato come sviluppo della CTC,
per toglierle i due limiti che il suo autore conosceva meglio di chiunque
altro: l'indipendenza fra i caratteri in uscita e il vincolo di un'uscita mai
più lunga dell'ingresso.

La capacità di scrivere mentre si ascolta, inoltre, non è garantita né dalla
CTC né dal trasduttore: dipende dall'encoder, la parte che ascolta. Un
encoder che, prima di decidere su un frame, ascolta la registrazione anche
dalla fine verso l'inizio, per sapere come finisce la parola, deve aspettare
che la registrazione sia terminata. Erano di questo tipo sia la rete
dell'articolo del 2006 sia quella del 2012. Con un encoder che guarda solo il
passato, la CTC e il trasduttore trascrivono in diretta; il decoder con
attenzione no, perché ha bisogno di tutto l'audio prima di cominciare.

`````{tab} Elementare

Si può anche scrivere mentre l’altro parla, come fa lo stenografo sotto
dettatura. Lo stenografo non aspetta la fine del discorso come l’interprete:
scrive mentre ascolta, e non torna mai indietro su ciò che ha già sentito. Ha
però sotto gli
occhi il foglio con ciò che ha appena scritto, e il foglio lo aiuta: se ha
scritto «buon», la parola successiva sarà più probabilmente «giorno» che
«gnorno».

Il trasduttore lavora nello stesso modo, e a ogni istante sceglie fra due
azioni. La prima è scrivere un carattere: allora rilegge il foglio aggiornato,
ma resta fermo sullo stesso punto dell'audio. La seconda è passare al frame
successivo senza scrivere niente. Questa seconda azione è il vuoto, che qui ha
una funzione
diversa: non separa più le lettere, dice soltanto «avanti». Alternando le due
azioni il trasduttore percorre tutto l'audio e produce tutto il testo, senza
mai tornare indietro e senza mai dimenticare le lettere già scritte. Qui le
due «L» di PALLA non hanno bisogno di niente in mezzo: nessuno fonde più i
simboli uguali, e la «L» si scrive semplicemente due volte.

Nessuno gli ha detto quando scrivere e quando spostarsi. I ritmi possibili
sono moltissimi, come i modi di etichettare i frame nella CTC, e durante
l'addestramento contano tutti insieme: a crescere è la probabilità totale,
non quella di un ritmo in particolare.

In teoria, restando fermo sullo stesso punto dell'audio, il trasduttore
potrebbe scrivere all'infinito, e nessuna regola glielo impedisce. Quando però
ha scritto le lettere di quel tratto di suono, l’«avanti» diventa la scelta
più votata, e il trasduttore si sposta. Che nessuna regola glielo impedisca si
vede in un modello addestrato male: se continua ostinatamente a scrivere,
produce una parola ripetuta finché qualcuno non lo ferma.

Nel trasduttore, il foglio che lo stenografo rilegge è una rete a sé, la
*prediction network* («la rete che prevede»): guarda le lettere già scritte e
dice che cosa ci si aspetta dopo. Nella CTC una rete del genere manca del
tutto.

`````

`````{tab} Superiore

Il trasduttore accoppia tre reti: un *encoder* (o *transcription network*), che
produce $\mathbf{h}_t$ dai frame acustici; una *prediction network*, che
produce $\mathbf{g}_u$ dai soli token già emessi $y_{\le u}$, cioè i primi $u$;
e una piccola *joint network*, che fonde le due rappresentazioni e le proietta
sul vocabolario esteso con il vuoto (dove il vuoto non separa più simboli
uguali, ma significa «passa al frame successivo»):

$$
p(s \mid t, u) =
\mathrm{softmax}\big(\mathbf{W}_o\,\phi(\mathbf{h}_t + \mathbf{g}_u)\big),
$$

dove $s$ è il simbolo candidato, $\phi$ è una non linearità (di solito la
tangente iperbolica) e $\mathbf{W}_o$ è la proiezione sul vocabolario (il
pedice la distingue dalla trascrizione $W$). Scritta in questa forma, la somma
presuppone che $\mathbf{h}_t$ e $\mathbf{g}_u$ abbiano la stessa dimensione;
per questo, nelle implementazioni, ciascuno dei due vettori passa prima per
una propria proiezione lineare,
$\phi(\mathbf{W}_h\mathbf{h}_t + \mathbf{W}_g\mathbf{g}_u + \mathbf{b})$. Nella
formulazione originale del 2012 i contributi delle due reti si sommavano
direttamente nello spazio delle uscite; la *joint network* con la non
linearità in mezzo è la forma che si è affermata in seguito, ed è quella che
si trova nelle librerie.

Lo spazio degli allineamenti non è più una sequenza di $T$ etichette, ma un
reticolo: emettere un token sposta di uno in verticale, emettere il vuoto
sposta di uno in orizzontale, e ogni cammino monotono che copre tutti i frame
ed emette tutti i token è un allineamento valido. L'ultimo simbolo è sempre un
vuoto, quello che chiude l'ultimo frame, quindi restano da disporre
liberamente $T-1$ vuoti e $U$ token. I cammini sono perciò
$\binom{T+U-1}{U}$, cioè $3\,162\,510$ per `PALLA` sui cinquanta frame
considerati prima, e non i $3\,478\,761$ di $\binom{T+U}{U}$, che è
l'espressione che si ottiene dimenticando il vuoto finale.

La probabilità della trascrizione è ancora la somma su tutti i cammini. Se
$\alpha(t,u)$ indica la massa dei cammini che sono arrivati al frame $t$ (ne
hanno chiusi $t-1$, un vuoto per ciascuno) dopo aver emesso i primi $u$ token,
vale la ricorsione

$$
\alpha(t,u) = \alpha(t-1,u)\,p(\varnothing \mid t-1,u)
+ \alpha(t,u-1)\,p(y_u \mid t,u-1), \qquad \alpha(1,0) = 1,
$$

e $p(y \mid \mathbf{X}) = \alpha(T,U)\,p(\varnothing \mid T,U)$. Le
transizioni sono due invece delle tre della CTC, e la loss è ancora
$-\log p(y \mid \mathbf{X})$ {cite}`graves2012sequence`.

Il costo che la formula non mostra riguarda la memoria. La *joint network* si
valuta in ogni nodo del reticolo e restituisce una distribuzione sull'intero
vocabolario $\mathcal{V}$ (vuoto compreso), quindi il tensore delle uscite ha
dimensione $T \times (U+1) \times |\mathcal{V}|$. Con mille frame, cento token
e quattromila sotto-parole si tratta di quattrocento milioni di numeri, pari a
$1{,}6$ GB in precisione singola per un solo esempio; per questo le
implementazioni calcolano il tensore a blocchi, oppure potano il reticolo
attorno a un allineamento stimato.

Da questa struttura seguono due conseguenze. La prima è che la *prediction
network* è a tutti gli effetti un modello di linguaggio interno, condizionato
ai token già emessi: il trasduttore modella cioè le dipendenze fra le uscite
che la CTC non ha modo di rappresentare. La seconda è che, con un encoder
causale, $\mathbf{h}_t$ dipende solo dai frame fino a $t$, quindi la
decodifica procede in sincronia con i frame e non ha bisogno della fine
dell'audio, cioè si trascrive mentre si ascolta.

L'encoder causale, però, va scelto deliberatamente. Nell'articolo del 2012 la
*transcription network* era una rete ricorrente bidirezionale, perché ogni
uscita dipendesse dall'intera sequenza in ingresso
{cite}`graves2012sequence`; per questo il trasduttore originale non
trascriveva mentre ascoltava (*streaming*). La versione che trascrive in
diretta è arrivata dopo, con un encoder che guarda solo il passato
{cite}`he2019streaming`.

Oggi l'encoder, sia di un trasduttore sia di un modello CTC, è spesso un
**Conformer** {cite}`gulati2020conformer`: un blocco Transformer in cui
l'auto-attenzione, che collega posizioni lontane, è affiancata da un modulo
convolutivo, che coglie le regolarità locali come il passaggio da un fonema al
successivo. I due moduli sono racchiusi fra due reti feed-forward, ciascuna con
il proprio contributo dimezzato nella connessione residua (struttura
«macaron»). Nella versione più grande, con $118{,}8$ milioni di parametri e una
*prediction network* LSTM, il Conformer ottiene su LibriSpeech un tasso di
errore sulle parole (WER) di $2{,}1\%$ sul parlato pulito e di $4{,}3\%$ sul
parlato più difficile senza modello di linguaggio, e rispettivamente di
$1{,}9\%$ e $3{,}9\%$ con un modello di linguaggio esterno.

`````

Il trasduttore è anche l'architettura che Google ha portato all'interno del
telefono. He e colleghi descrivono un riconoscitore che trascrive in diretta
senza inviare l'audio a un server, e che su un telefono Pixel è due volte più
veloce del tempo reale {cite}`he2019streaming`. Sono le condizioni
della dettatura, in cui la trascrizione deve comparire mentre si parla e il
modello deve funzionare all'interno del dispositivo.

## Whisper e i Transformer end-to-end

Nel settembre 2022 OpenAI pubblica **Whisper**. La sua novità è una rete
sola, che riceve lo spettrogramma log-mel del suono e
restituisce il testo, senza un dizionario di pronuncia né un modello di
linguaggio separati. La rete è un Transformer diviso in encoder e decoder,
come nei modelli con attenzione. Il log-mel è lo spettrogramma consueto, con
le altezze sonore («mel») e i volumi («log») misurati come li percepisce
l'orecchio, e non come li misurerebbe uno strumento. La catena è la stessa
della figura di Whisper nel {doc}`capitolo sull'audio </Audio/overview>`, con
il blocco del Transformer aperto nelle sue due metà.

```{figure} ../figures/come-funziona-whisper.svg
:name: fig-whisper
:alt: "Catena di quattro blocchi in fila: l'onda sonora in ingresso, campionata sedicimila volte al secondo, diventa uno spettrogramma log-Mel (tempo per frequenza), che entra in un encoder Transformer; l'uscita dell'encoder alimenta un decoder autoregressivo, e sotto il decoder escono i token di testo uno dopo l'altro, «⟨it⟩ Buon giorno». Non ci sono moduli separati per il dizionario di pronuncia o per il modello di linguaggio."
:width: 96%

La catena di Whisper, tutta qui. Fra lo spettrogramma e il testo non c'è
nessuno stadio con regole scritte a mano: encoder e decoder sono addestrati
insieme, in un pezzo solo.
```

Nella {numref}`fig-whisper` mancano i componenti che un riconoscitore a stadi
deve mettere a punto lingua per lingua. Sono tre: il modello acustico, che
giudica a quali suoni somiglia ogni frammento; il modello di linguaggio; e,
fra i due, il **dizionario di pronuncia**, un elenco compilato a mano che
indica di quali fonemi è composta ogni parola. La catena di montaggio della
{numref}`fig-asr-pipeline` mostrava i primi due, mentre il dizionario non
compare in nessuna delle due figure.

I tre compiti restano anche in Whisper, ma nessun componente li svolge
separatamente: sono distribuiti nei pesi, cioè nei numeri che la rete ha
imparato. Con un modello solo non c'è più niente da compilare a mano lingua
per lingua, a cominciare dal dizionario di pronuncia: per aggiungere una
lingua basta altro audio con la relativa trascrizione, senza scrivere un
componente su misura.

Che convenga riunire molte lingue e molti compiti nella stessa rete, però,
dipende dalle dimensioni del modello. Gli autori di Whisper lo misurano sul
riconoscimento dell'inglese: a parità di calcolo, i modelli piccoli addestrati
su tutte le lingue e su tutti i compiti sbagliano più di quelli addestrati sul
solo inglese, e soltanto i modelli più grandi rovesciano il confronto.

[La forza di Whisper, del resto, sta più nei dati che
nell'architettura]{.pt-matita}: 680.000 ore di audio raccolte dal web con
**etichettatura debole** (*weak supervision*), cioè con trascrizioni già
presenti in rete, scritte da qualcuno per i propri scopi e non per addestrare
un modello.

«Debole», tuttavia, non vuol dire «non curata». Gli autori filtrano le
trascrizioni con controlli automatici, scartando quelle prodotte da altri
riconoscitori (chi impara da un altro riconoscitore ne eredita gli errori) e
i duplicati, e ispezionano a mano le fonti con più errori, per eliminarle.
Scartano anche le coppie in cui la lingua parlata è diversa da quella
scritta, con un'eccezione importante: se il testo è in inglese la coppia
resta, e diventa un esempio di traduzione. Queste coppie corrispondono a
125.000 ore, e sono la ragione per cui lo stesso modello, oltre a
trascrivere, traduce.

Le ore di audio coprono quasi cento lingue, l'inglese e altre novantasei, ma
non in modo uniforme: all'inglese ne spettano circa due terzi, e la maggior
parte delle altre lingue resta sotto le mille ore. Da qui viene la differenza
di qualità fra l'inglese e le altre lingue. Gli autori la quantificano con una
regressione fatta *fra* le lingue: il tasso di errore, cioè la quota di
parole sbagliate, si dimezza ogni volta che le ore di addestramento si
moltiplicano per sedici. Passando da mille a sedicimila ore l'errore atteso
si dimezza, e per dimezzarlo ancora ne servirebbero
duecentocinquantaseimila: i dati necessari per migliorare crescono in fretta.

La regressione, però, confronta lingue diverse, e non afferma che portare a
sedicimila ore una lingua specifica ne dimezzerebbe l'errore: l'articolo non
misura questo effetto.

Con lo stesso modello Whisper trascrive, traduce verso l'inglese e riconosce la
lingua. A stabilire quale dei tre compiti svolgere sono alcune istruzioni
inserite nel decoder sotto forma di simboli che non si pronunciano, chiamati
*token* speciali: uno indica in che lingua si sta parlando, un altro se il
compito è trascrivere o tradurre. La sequenza del decoder è
`<|startoftranscript|> <|it|> <|transcribe|> <|notimestamps|>`, poi il testo,
poi `<|endoftext|>`. In addestramento il modello impara a predire anche i token
speciali; quando lo si usa, invece, il compito e la scelta sui tempi gli si
danno in ingresso, e la lingua si può indicare oppure lasciar riconoscere al
modello. Il token `<|nospeech|>` indica che nella finestra non parla nessuno.
Se servono i tempi, al posto di `<|notimestamps|>` il modello scrive token
temporali, quantizzati a $20$ ms, prima e dopo ogni frase.

L'addestramento chiede soltanto di prevedere il token successivo, con la
stessa entropia incrociata dei modelli di linguaggio, senza CTC e senza un
modello di linguaggio esterno {cite}`radford2022robust`.[^whisper-ingresso]

Per Whisper gli autori rivendicano un merito preciso, diverso dallo sbagliare
meno di tutti: peggiorare meno degli altri quando lavora su dati diversi da
quelli su cui è stato addestrato. Per confrontare i riconoscitori si usano dei
benchmark, che sono prove d'esame standard: raccolte di registrazioni
accompagnate dalla trascrizione corretta, uguali per tutti i sistemi.

La grandezza che gli autori misurano è la robustezza *zero-shot*, cioè il
comportamento di Whisper su una prova su cui non è mai stato addestrato. Su
queste prove Whisper ottiene risultati migliori di quanto le sue prestazioni su
LibriSpeech, la raccolta presa come riferimento, lascerebbero prevedere.
Inoltre, quando il rumore di fondo aumenta, peggiora più lentamente dei
quattordici modelli addestrati su LibriSpeech con cui viene confrontato,
soprattutto con i rumori naturali come il brusio di un locale. Sull'audio
pulito, invece, i modelli addestrati appositamente per quella prova restano più
precisi.

La valutazione di Whisper ha anche un punto debole. I dati di addestramento
vengono dal web, e sul web si trovano anche i benchmark: se le frasi
dell'esame erano già presenti nel materiale di studio, il voto è gonfiato. Gli
autori dichiarano di aver tolto dai dati di addestramento le trascrizioni
presenti anche nelle prove, ma per una sola raccolta (TED-LIUM 3,
registrazioni di conferenze TED) e confrontando le trascrizioni scritte, non
l'audio; una
registrazione ripubblicata altrove con parole leggermente diverse sarebbe
passata inosservata.

Restano due precisazioni, per non attribuire a Whisper meriti che non ha e
difetti che non sono soltanto suoi.

La prima riguarda la catena a stadi. Il passaggio a una rete sola non è
cominciato con Whisper, che ne è soltanto l'esempio più visibile: era
cominciato anni prima con la CTC e i modelli con attenzione. La vecchia
catena, poi, non è nemmeno scomparsa. Dove le parole da riconoscere sono poche
e note in anticipo (i comandi di un centralino telefonico, i codici letti ad
alta voce in un magazzino), i sistemi a stadi restano in uso, perché sono
piccoli e la grammatica delle frasi ammesse si può cambiare senza riaddestrare
niente. Anche un modello end-to-end si può vincolare a un elenco di parole,
ma per farlo servono un grafo di decodifica o un addestramento specifico.

La seconda riguarda la trascrizione in diretta. Whisper è così noto che si
finisce per credere che faccia tutto, ma non trascrive in diretta. Prima di
scrivere la prima parola deve aver ascoltato tutto l'audio che ha ricevuto, e
lo riceve trenta secondi alla volta: per questo trascrive a blocchi. A produrre
la dettatura che compare sullo schermo mentre parli sono invece i trasduttori,
end-to-end come Whisper ma capaci di tenere il passo dell'audio frame per
frame.

Dal decoder con attenzione derivano anche i limiti di Whisper, che gli
autori stessi dichiarano. Il decoder non è obbligato a scorrere l'audio in
avanti, e quando il legame fra testo e suono si allenta ciò che resta è un
ottimo modello di linguaggio, che continua a scrivere senza più guardare il
suono. Sull'audio lungo il problema si aggrava, perché ogni finestra di trenta
secondi comincia nel punto in cui il modello stesso ha deciso che finiva la
precedente: se questa decisione è sbagliata, l'errore passa alla finestra
successiva.

L'articolo elenca tre sintomi: le prime o le ultime parole di un segmento
che non vengono trascritte, i cicli di ripetizione e il testo inventato di
sana pianta, detto *allucinato*, in cui il modello scrive parole che nessuno
ha pronunciato. Lo si osserva nei sottotitoli automatici che riempiono di
frasi un passaggio in cui non parla nessuno.

Per questo la decodifica che a ogni passo prende il simbolo più probabile,
detta *ingorda* (*greedy*), qui non basta. Nella forma somiglia al percorso
migliore della CTC, ma il suo difetto è diverso. Nella CTC il problema era che
molti percorsi diversi davano la stessa frase; qui ogni scelta condiziona
tutte quelle successive, e un errore iniziale può chiudere il decoder in un
ciclo di ripetizioni da cui non esce più. Al suo posto gli autori usano una
ricerca a fascio con cinque ipotesi, e quando il testo prodotto appare
sospetto alzano la temperatura, il parametro che decide quanto il modello
resta legato alla propria prima scelta. È la stessa temperatura dei
{doc}`grandi modelli linguistici </Transformers/llm>`.

Il sospetto nasce da due controlli automatici, che non richiedono nessuno che
ascolti. Il primo misura quanto il testo si comprime: un testo che si ripete si
comprime moltissimo, e se il rapporto di compressione (misurato con gzip)
supera $2{,}4$ si scarta il pezzo. Il secondo misura quanto la rete era sicura
di ciò che ha scritto: se la log-probabilità media dei token generati scende
sotto $-1$, si scarta il pezzo anche in questo caso. Un pezzo scartato si
rigenera a una temperatura più alta, che sale da $0$ fino a $1$ a passi di
$0{,}2$ {cite}`radford2022robust`. Una temperatura alta rende il modello meno
legato alla parola che gli sembra ovvia, e prima o poi lo porta a provarne una
diversa: basta una parola diversa per interrompere il ciclo.

## Il modello di linguaggio nella decodifica

Il suono, da solo, non basta mai a decidere la trascrizione. In italiano, ad
esempio, «l'ago» e «lago», «l'una» e «luna» si pronunciano nello stesso modo, e
a scegliere fra le due è il contesto. Per questo serve il modello di
linguaggio (LM), che sa quali sequenze di parole formano frasi plausibili e
sposta la trascrizione verso ciò che «suona» come italiano corretto.

Il modo in cui il modello di linguaggio entra nel riconoscitore è cambiato
nel tempo. Nei sistemi classici non interveniva dopo il riconoscitore, ma ne
faceva parte. Prima di ascoltare, quei sistemi riunivano in un'unica rete di
percorsi tutto ciò che si poteva dire: collegavano gli stati degli HMM ai
fonemi, i fonemi alle parole attraverso il dizionario di pronuncia e le parole
alle frasi attraverso il modello di linguaggio.

Ogni collegamento aveva un costo, pari al logaritmo di una probabilità
cambiato di segno, così che sommare i costi lungo un percorso equivale a
moltiplicarne le probabilità. Trascrivere voleva dire cercare il percorso di
costo minimo, con l'algoritmo di Viterbi e un fascio di candidati aperti.
Quella rete si chiama **trasduttore a stati finiti pesato** (*weighted
finite-state transducer*, WFST), e un peso regolava quanto contassero i
giudizi del modello di linguaggio rispetto a quelli del modello acustico.

Nei modelli end-to-end quella rete non si costruisce più, e lo stesso effetto
si ottiene in due modi. Nel primo si somma il punteggio di un modello di
linguaggio esterno a quello del riconoscitore a ogni passo della ricerca a
fascio: è la **fusione superficiale** (*shallow fusion*)
{cite}`kannan2018analysis`. Nel secondo si lascia terminare la ricerca, e poi
si riordinano con il modello di linguaggio le prime $n$ ipotesi che ha
prodotto.

Quanto serva il modello di linguaggio esterno, però, dipende dall'architettura.
Un modello con decoder autoregressivo, come Whisper o *Listen, Attend and
Spell*, sceglie ogni pezzo di testo in base a quelli già scritti, e per questo
ha già al suo interno un modello di linguaggio, imparato implicitamente. Un
modello esterno serve comunque, e Kannan e colleghi lo misurano. Con la
fusione superficiale, un modello di linguaggio a rete ricorrente porta un
decoder con attenzione dal 10,3 al 6,9 per cento di parole sbagliate sul corpus
del *Wall Street Journal*, in cui si legge ad alta voce testo di giornale.
Sulle ricerche vocali lo porta dal 7,7 al 7,0.

Il guadagno relativo è del 33% sul primo compito e del 9% sul secondo, che
dispone di molte più trascrizioni di addestramento (quindici milioni di
enunciati). Su quel compito il modello di linguaggio interno del decoder è già
competitivo, e quello esterno aggiunge poco.

Un modello CTC, invece, decide ogni frame guardando il suono e mai le lettere
già scritte: [non ha un posto in cui collocare un modello di linguaggio
interno, e quello esterno conta molto di più]{.pt-matita}. Lo mostrano
Baevski e colleghi con wav2vec 2.0 e una testa CTC a caratteri
{cite}`baevski2020wav2vec`. Rifinito su dieci minuti di parlato trascritto, e
decodificato senza modello di linguaggio, il riconoscitore sbaglia il 40,2 per
cento delle parole sugli audiolibri puliti di LibriSpeech, e gli errori sono
quasi tutti di ortografia: parole quasi giuste che non esistono (*coud* per
*could*, *stil* per *still*). Con un modello di linguaggio Transformer
l'errore scende al 4,8. Rifinito su tutte le 960 ore trascritte, il
riconoscitore passa dal 2,2 all’1,8: il modello di linguaggio serve sempre, ma
il suo contributo cala al crescere delle trascrizioni disponibili.

Il trasduttore sta in mezzo, perché la sua *prediction network* è proprio il
modello di linguaggio interno che alla CTC mancava.

## Misurare gli errori: il Word Error Rate

Come si stabilisce che una trascrizione è «buona»? La metrica standard è il
**Word Error Rate** (WER), il tasso di errore sulle parole. Si basa sulla
{doc}`distanza di edit </NaturalLanguageProcessing/strumenti-classici>` che
portava da *carta* a *casa*, cioè sul numero minimo di correzioni (sostituire
una parola, toglierla, aggiungerne una) che trasformano la trascrizione
prodotta in quella di riferimento. Per il WER la distanza si calcola sulle
parole invece che sulle lettere, e la si divide per la lunghezza del
riferimento.

$$
\text{WER} = \frac{S + D + I}{N},
$$

dove $S$ è il numero di sostituzioni, $D$ quello delle cancellazioni, $I$
quello delle inserzioni e $N$ il numero di parole del riferimento, che è
anche uguale a $S + D + C$, con $C$ il numero di parole corrette. I nomi degli
errori sono dati dal punto di vista del sistema, non di chi corregge: una
*cancellazione* è una parola che il sistema ha omesso, un’*inserzione* è una
parola che ha aggiunto di sua iniziativa. Chi corregge compie l'operazione
opposta: reinserisce la parola omessa e toglie quella aggiunta.

Un WER più basso indica una trascrizione migliore: $0$ corrisponde alla
trascrizione perfetta, e il rapporto può superare $1$. Poiché $N = S + D + C$,
la condizione perché il rapporto superi l'unità, $S + D + I > N$, equivale a
$S + D + I > S + D + C$, dove $S$ e $D$ compaiono in entrambi i membri e si
cancellano. Resta $I > C$: basta che le parole aggiunte siano più di quelle
corrette, e non serve che siano più delle parole del riferimento. Succede nelle
tabelle di Whisper, dove il WER dei modelli piccoli supera il 100 per cento in
diverse lingue: in quelle lingue il modello aggiunge più parole di quante ne
riconosca correttamente {cite}`radford2022robust`.

Vediamo un esempio completo, calcolato come quello fra *carta* e *casa* ma
sulle parole. Il riferimento è «il gatto nero salta sul muro», di sei parole;
il sistema ha scritto «il gatto nemo salta muro». Gli errori sono due: il
sistema ha scritto «nemo» al posto di «nero» (una sostituzione) e ha omesso
«sul» (una cancellazione). Con due errori su sei parole il WER è
$2/6 = 0{,}33$, cioè il 33%.

Trovare quei due errori a occhio è facile su sei parole e impossibile su
seicento, perché le combinazioni di correzioni possibili sono moltissime, e
fra tutte cerchiamo quella con il minor numero di correzioni. Si riempie
allora la stessa tabella del calcolo fra *carta* e *casa*, quella della
distanza di edit, detta anche distanza di Levenshtein.

```python
import numpy as np

def wer(rif, ip):
    r, h = rif.split(), ip.split()
    # matrice di distanza di edit riempita per programmazione dinamica
    D = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    D[:, 0] = np.arange(len(r) + 1)   # cancellazioni pure
    D[0, :] = np.arange(len(h) + 1)   # inserzioni pure
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            costo = 0 if r[i - 1] == h[j - 1] else 1
            D[i, j] = min(D[i - 1, j] + 1,          # cancellazione
                          D[i, j - 1] + 1,          # inserzione
                          D[i - 1, j - 1] + costo)  # sostituzione (o parola uguale)
    return D[len(r), len(h)] / len(r)

print(round(wer("il gatto nero salta sul muro",
                "il gatto nemo salta muro"), 3))
```

```text
0.333
```

Il WER è comodo, ma fragile. Confronta le parole come stringhe di caratteri,
quindi «9:30» contro «nove e trenta» vale tre errori, e una maiuscola o una
virgola ne valgono uno ciascuna, anche quando la trascrizione è giusta. Per
questo ogni confronto presuppone una normalizzazione del testo, applicata sia
al riferimento sia all'ipotesi e identica per tutti i sistemi: è la
normalizzazione della {doc}`sintesi vocale </SpeechRecognition/sintesi-vocale>`
percorsa al contrario.

Gli autori di Whisper hanno scritto un normalizzatore apposta, e su alcune
raccolte la sola normalizzazione abbassa il WER fino alla metà, quasi sempre a
causa di una particolarità del riferimento, come le contrazioni inglesi
separate da uno spazio. Avvertono anche del rischio: poiché il normalizzatore è
stato sviluppato osservando gli errori di Whisper, potrebbe essere adattato al
suo stile. Lo hanno messo a confronto con un normalizzatore scritto da altri,
quello del progetto FairSpeech: sulla maggior parte delle raccolte i due si
equivalgono, ma su tre (WSJ, CallHome, Switchboard) il loro abbassa il WER di
Whisper molto più di quanto abbassi quello degli altri modelli
{cite}`radford2022robust`. [Un WER riportato senza dire come è stato
normalizzato il testo, dunque, non si può confrontare con nessun
altro]{.pt-matita}.

Anche dopo la normalizzazione, il WER resta una misura grezza. Pesa allo
stesso modo un errore grave e uno banale, e penalizza le lingue che uniscono
più parole in una sola: in tedesco *Geschwindigkeitsbegrenzung* («limite di
velocità») è una parola sola, quindi sbagliarne una sillaba conta come
sbagliarla tutta, mentre in italiano lo stesso errore colpirebbe una parola su
tre. Per questo, accanto al WER, si riporta spesso il **Character Error Rate**
(CER), che usa la stessa formula con i caratteri al posto delle parole.

Come ogni media calcolata su una prova finita, il WER ha un margine di
incertezza: su poche centinaia di parole, uno scarto di un decimo di punto non
basta a distinguere due sistemi, e l'intervallo si può stimare, per esempio,
ricampionando le frasi della prova. Nessuna misura, però, coglie del tutto ciò
che conta davvero: se la frase trascritta, letta da una persona, significa
ancora la cosa giusta.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L'audio è lunghissimo e il testo è corto, e nessuno indica quale pezzetto di
  suono corrisponde a quale lettera: è il problema centrale del riconoscimento
  vocale, quello dell'allineamento.
- La CTC lo aggira con il simbolo «vuoto»: prova tutti i modi di etichettare i
  frame e somma le probabilità di quelli che danno la parola giusta. I modelli
  con attenzione, invece, scrivono una lettera alla volta, tornando ogni volta
  a guardare il pezzo di audio che serve. Il trasduttore lavora come uno
  stenografo: scrive mentre ascolta, senza tornare indietro e con sotto gli
  occhi il foglio con ciò che ha già scritto.
- Per trovare la trascrizione non basta prendere il simbolo più votato in ogni
  frame: così si ottiene il percorso più probabile, che in generale non
  coincide con la parola più probabile. La si cerca a fascio, tenendo aperte
  più strade.
- Whisper riunisce tutto in un modello solo, che lavora in molte lingue
  insieme. Se perde il legame fra suono e testo, continua a scrivere senza
  guardare il suono: da qui vengono le frasi inventate che ogni tanto
  compaiono nei sottotitoli automatici.
- Il modello di linguaggio è la parte del sistema che sceglie fra «l'ago» e
  «lago», e serve soprattutto alla CTC, che da sola non sa niente delle lettere
  già scritte. Il WER conta quante correzioni servono per sistemare una
  trascrizione e divide il risultato per il numero di parole: più è basso,
  meglio è.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Audio e testo hanno lunghezze diverse e l'allineamento fra i due non è noto:
  è il problema centrale dell'ASR.
- La CTC lo risolve con il simbolo «vuoto» e con la somma su tutti gli
  allineamenti possibili. In cambio assume l’indipendenza condizionale fra i
  frame e impone il vincolo $T \ge U + r$ sulle posizioni in uscita
  dall'encoder (dopo il sottocampionamento), che le preclude il verso opposto
  (la sintesi, dove il testo è più corto del suono). I modelli con attenzione
  imparano l'allineamento in modo morbido, un token alla volta, ma perdono la
  monotonia e lo streaming. Il trasduttore {cite}`graves2012sequence` conserva
  il reticolo monotono e vi aggiunge una *prediction network*, cioè un LM
  interno. Per CTC e trasduttore, lo streaming richiede un encoder causale.
- Addestramento e decodifica sono problemi distinti: il *best path* non
  massimizza $p(y \mid \mathbf{X})$, e la beam search della CTC somma i
  percorsi che collassano nello stesso prefisso invece di metterli in
  concorrenza.
- I Transformer end-to-end come Whisper {cite}`radford2022robust` uniscono
  acustica, pronuncia e linguaggio in un solo modello multilingue (il log-mel
  resta calcolato fuori dalla rete). *Zero-shot* indica il protocollo (nessuna
  messa a punto sulla prova d'esame), e ciò che si misura è quanto il modello
  peggiora fuori dai dati di addestramento, non quanto è preciso in assoluto. I
  loro cicli di ripetizione nascono quando l'allineamento fra testo e audio si
  perde.
- Il modello di linguaggio disambigua gli omofoni, si integra con la *shallow
  fusion* o riordinando le prime $n$ ipotesi, e conta di più nella CTC, che
  non ne ha uno implicito; il suo contributo cala al crescere delle ore
  trascritte. Il WER misura gli errori come distanza di edit fra parole, va
  minimizzato, può superare $1$, e non è confrontabile senza conoscere la
  normalizzazione del testo con cui è stato calcolato.
```

`````

Il percorso dal suono al testo si può anche rovesciare:
{doc}`La voce sintetica </SpeechRecognition/sintesi-vocale>` parte dal testo e
ne ricava una voce.

[^whisper-ingresso]: L'ingresso è fisso: $30$ s ricampionati a $16$ kHz, un
    log-mel da $80$ bande con finestre di $25$ ms ogni $10$ ($3000$ colonne);
    due convoluzioni, la seconda con passo due, dimezzano le colonne, e
    l'encoder lavora su $1500$ posizioni, una ogni $20$ ms. La famiglia va da
    $39$ milioni di parametri (quattro blocchi larghi $384$) a $1{,}55$
    miliardi (trentadue larghi $1280$) {cite}`radford2022robust`.

---
titolo_ricerca: "Spettrogramma e MFCC: dal suono alle feature"
descrizione: "Come si trasforma un suono in numeri per un modello: campionamento
  e teorema di Nyquist, trasformata di Fourier, spettrogramma, scala mel e
  MFCC."
---
# Dal suono alle feature

Pronunciare una parola vuol dire, dal punto di vista fisico, mettere in
movimento dell'aria. Le corde vocali vibrano, l'aria si comprime e si dirada
(si *rarefà*, dicono i fisici), e un'onda di pressione viaggia fino al timpano
di chi ascolta, o alla membrana di un microfono. Negli anni Quaranta, ai Bell
Labs, il gruppo guidato da Ralph Potter costruì il *sound spectrograph*, una
macchina che trasformava quest'onda in un'immagine {cite}`koenig1946sound`.
Il gruppo chiamò quelle immagini *visible speech*, "parola visibile",
riprendendo il titolo dell'alfabeto fonetico che Alexander Melville Bell aveva
pubblicato ottant'anni prima {cite}`potter1947visible`.

Oggi quasi ogni sistema che deve riconoscere un suono (una voce, un canto, un
allarme) compie lo stesso percorso, prima ancora di provare a capire *cosa*
quel suono significhi: trasforma l'onda in numeri, e i numeri in un'immagine su
cui un modello sa lavorare. Le grandezze numeriche con cui si descrive un
esempio a un modello si chiamano **feature**. Per un suono possono essere i
valori stessi dell'onda, misurati istante per istante, o rappresentazioni più
elaborate, fino allo spettrogramma log-mel. La scelta dipende da che cosa il
modello deve riconoscere.

## Il suono come numeri

Un microfono trasforma la variazione di pressione dell'aria in un segnale
elettrico: al suo interno una membrana si sposta seguendo la pressione, e il
suo spostamento diventa una tensione che si può misurare. Il movimento della
membrana è un'oscillazione, che ricopia quella dell'aria. Il numero di volte al
secondo in cui l'aria si comprime e si dirada si chiama **frequenza**, e si
misura in hertz (Hz); mille hertz equivalgono a un kilohertz (kHz). A una
frequenza alta corrisponde un suono acuto, a una frequenza bassa un suono
grave. Ad esempio, il la del diapason oscilla 440 volte al secondo, cioè a
440 Hz, e la stessa nota un'ottava sopra oscilla il doppio delle volte, 880.

Per portare l'oscillazione dentro un computer, il segnale si misura a
intervalli regolari. Ciascuna misura, il valore del segnale in un istante
preciso, si chiama **campione**, e l'operazione di prendere i campioni si dice
campionare. In questo contesto il termine ha un significato diverso da quello
che ha in statistica, dove un campione è un gruppo di esempi estratti da una
popolazione.

Un suono digitale è una sequenza di campioni, e per ottenerla restano
due scelte da fare: quanti campioni prendere al secondo, cioè la *frequenza di
campionamento*, e con quanta precisione scrivere ciascuno, cioè la
*risoluzione*, che si misura in bit. Alla prima risponde il teorema di
Nyquist. Per la seconda la scelta abituale è di sedici bit per campione: ogni
bit è una risposta sì/no, e ogni risposta raddoppia i casi possibili, per cui
con sedici risposte si distinguono 65.536 livelli. Il gradino fra due livelli
vicini è allora un sessantacinquemillesimo dell'intera escursione del segnale,
e in un ascolto normale l'orecchio non lo percepisce. Con otto bit il gradino
sarebbe un duecentocinquantaseiesimo dell'escursione, e un suono debole
sarebbe più piccolo del gradino stesso.

Eppure WaveNet, una rete che genera l'onda un campione alla volta, lavora
proprio con 256 livelli, e {doc}`Generare suono e musica
</Audio/generazione-audio>` racconta il trucco con cui li fa bastare.

`````{tab} Elementare

Un sismografo disegna una scossa con un pennino che sale e scende su un rullo
di carta. La macchina che registra un suono fa lo stesso, ma invece di una
linea scrive dei numeri: annota la posizione della membrana del microfono,
migliaia di volte al secondo. Il risultato è una lista lunghissima, che per
ogni istante dice quanto la membrana era spostata "in avanti" o "indietro".
[Per il computer un suono è soltanto questo: una sequenza di numeri che sale e
scende nel tempo]{.pt-matita}. Quando il suono è forte i numeri sono grandi,
positivi o negativi; quando c'è silenzio sono vicini allo zero.

Restano da prendere due decisioni: ogni quanto guardare la membrana, e con
quanta precisione scrivere la posizione osservata. Il pennino può fermarsi in
qualunque punto, il numero no: ogni misura viene arrotondata alla tacca
più vicina di un righello, e il numero di tacche è fissato una volta per tutte.

`````

`````{tab} Superiore

Il suono è un segnale continuo $x(t)$, che descrive l'ampiezza dell'onda di
pressione in funzione del tempo. La digitalizzazione consiste in due
operazioni. Il **campionamento** discretizza il tempo: misura $x$ a intervalli
regolari $T_s$ e ottiene la sequenza $x[n] = x(nT_s)$. La **quantizzazione**
discretizza l'ampiezza, riducendola a un numero finito di livelli. Con la
codifica PCM a $b = 16$ bit ogni campione è un intero che può assumere
$2^{16} = 65536$ valori. Un secondo di audio "CD" è, per ogni canale, un
vettore di $44\,100$ interi, uno per campione.

[Sotto le ipotesi del teorema di Nyquist il campionamento non perde niente,
mentre la quantizzazione perde sempre]{.pt-matita}. Consideriamo un'escursione
$[-A, A]$ divisa in livelli con passo uniforme $\Delta = 2A/2^b$. L'errore di
arrotondamento sta in $[-\Delta/2, \Delta/2]$. Se il segnale è abbastanza
vario, l'errore è scorrelato da $x$, e lo si modella come un rumore uniforme di
varianza $\Delta^2/12$. Per una sinusoide a piena scala, di potenza $A^2/2$, il
rapporto segnale-rumore di quantizzazione vale

$$
\mathrm{SNR} = 10\log_{10}\frac{A^2/2}{\Delta^2/12} = 6{,}02\,b + 1{,}76\ \text{dB},
$$

pari a circa $98$ dB a $16$ bit e $50$ a $8$: ogni bit in più aggiunge sei
decibel. Il calcolo però presuppone un segnale a piena scala. La varianza del
rumore, $\Delta^2/12$, resta la stessa qualunque sia il segnale; ne segue che
un suono dieci volte più debole perde $20$ dB di SNR, e che un sussurro a $8$
bit finisce sotto il rumore di quantizzazione. A livelli così bassi, inoltre,
l'errore smette di somigliare a un rumore indipendente, e il modello uniforme
non vale più. Questo difetto si corregge con la compansione $\mu$-law,
descritta in {doc}`Generare suono e musica </Audio/generazione-audio>`, che
addensa i livelli dove l'ampiezza è piccola, in modo che l'SNR resti quasi
costante.

`````

## Quanti campioni al secondo? Il teorema di Nyquist

Quante misure al secondo servono per non perdere informazione? Se le misure
sono troppo poche compare l’**aliasing**: una frequenza troppo alta per il
ritmo delle misure si presenta come una frequenza più bassa, che nel suono non
c'era. Se le misure sono troppe, crescono la memoria e il calcolo necessari,
senza alcun guadagno. La parola «frequenza» ha qui due significati, che vanno
tenuti distinti. La frequenza di un suono dice se il suono è acuto o grave, e
dipende dal suono stesso; la **frequenza di campionamento** $f_s$ dice quante
misure al secondo si prendono, ed è una scelta di chi registra. Tutte e due si
misurano in hertz, e per questo è facile confonderle.

`````{tab} Elementare

Nei film capita che le ruote delle auto sembrino girare al contrario, o stare
ferme. Succede perché la telecamera scatta troppo poche foto al secondo per
seguire la rotazione della ruota. Con il suono accade la stessa cosa: un
fischio troppo acuto per il numero di misure che stiamo prendendo non sparisce,
ma si traveste, e ricompare più grave di quanto era, come una nota che nessuno
ha mai suonato.

Una volta impresso sulla pellicola, il travestimento non si può più
smascherare: la ruota che sembra girare al contrario è indistinguibile da una
ruota che gira davvero al contrario. Per questo, prima di misurare, il suono
attraversa un filtro che lascia passare le note gravi e ferma quelle troppo
acute: se il fischio viene tolto prima della misura, non ha modo di
travestirsi.

La regola per evitare il travestimento è semplice: [bisogna misurare più del
doppio delle volte rispetto alla vibrazione più rapida che vogliamo
catturare]{.pt-matita}. Il doppio ha una ragione precisa: per accorgersi che
qualcosa sale e scende bisogna sorprenderlo almeno due volte a ogni
oscillazione, una volta mentre è in alto e una mentre è in basso. Chi guarda
una volta sola per oscillazione lo ritrova sempre nello stesso punto, e lo vede
fermo, come la ruota del film.

Ad esempio, l'orecchio umano sente fino a circa 20.000 oscillazioni al
secondo, quindi servono più di 40.000 misure al secondo: i CD ne prendono
44.100, con un margine lasciato apposta. Per la voce al telefono ne bastano
8.000, perché la linea, prima di misurare, elimina le oscillazioni oltre le
3.400 al secondo, e quasi tutta la voce sta al di sotto di quella soglia. Il
margine fra il doppio di 3.400 e gli 8.000 serve perché nessun filtro taglia in
modo netto.

Il valore intermedio, 16.000 misure al secondo, è la scelta abituale dei
sistemi che elaborano la voce. Per la musica non basta, e si arriva a 48.000:
il suono brillante di un piatto della batteria, o il fischio acutissimo di
certi uccelli, stanno a frequenze così alte che la voce non le raggiunge.

`````

`````{tab} Superiore

La risposta è il **teorema del campionamento** di Nyquist–Shannon: un segnale
in banda base, con lo spettro compreso fra $0$ e $f_{\max}$, si ricostruisce
senza perdita purché la frequenza di campionamento soddisfi

$$
f_s > 2\,f_{\max},
$$

dove $f_{\max}$ è la frequenza oltre la quale lo **spettro** del segnale è
nullo. Lo spettro è la decomposizione del segnale in frequenze pure, prodotta
dalla trasformata di Fourier; per un segnale che non sia una sinusoide pura,
«la frequenza più alta» si può definire soltanto attraverso questa
decomposizione, perciò l'enunciato di Nyquist ha bisogno della
trasformata.

La soglia $f_s/2$ prende il nome di **frequenza di Nyquist**. Se lo spettro è
nullo oltre $f_{\max}$ (segnale *a banda limitata*), il teorema
fornisce anche la ricostruzione esplicita,

$$
x(t) = \sum_{n=-\infty}^{\infty} x[n]\,\operatorname{sinc}\!\Big(\frac{t - nT_s}{T_s}\Big),
\qquad \operatorname{sinc}(u) = \frac{\sin \pi u}{\pi u},
$$

un'interpolazione con un nucleo che si estende all'infinito nei due versi:
esatta in teoria, approssimata in pratica con un filtro troncato. Se invece il
segnale contiene componenti oltre la soglia, queste si "ripiegano" su frequenze
più basse, e il risultato è l'aliasing. Un coseno $\cos(2\pi f t + \varphi)$
produce infatti gli stessi campioni di un coseno a frequenza $|f - k f_s|$, per
ogni intero $k$, con la fase di segno opposto quando $f - k f_s < 0$; dopo il
campionamento è quindi indistinguibile dalla sua immagine nella banda
$[0, f_s/2]$. Ad esempio, un tono a $5$ kHz campionato a $8$ kHz dà esattamente
gli stessi campioni di un tono a $3$ kHz con la fase cambiata di segno. Gli
artefatti dell'aliasing sono irreversibili, [e per questo si applica un filtro
anti-aliasing (passa-basso) *prima* di campionare]{.pt-matita}. La voce viene
di solito trattata a $f_s = 16\,\text{kHz}$, un buon compromesso tra fedeltà e
peso dei dati.

`````

## Dal tempo alla frequenza: la trasformata di Fourier

La sequenza dei campioni si chiama **forma d'onda** (*waveform*) e descrive,
istante per istante, quanto la membrana era spostata in avanti o indietro, come
il tracciato di un sismografo. La forma d'onda mostra *quando* il suono è forte
o debole, ma non di quali "note" è composto; eppure è proprio questa
composizione a distinguere una "a" da una "i", o la voce di una persona da
quella di un'altra.

Per leggere questa composizione bisogna rappresentare il segnale in un altro
modo, e l'operazione che lo fa si chiama **trasformata di Fourier**. Nella
forma usata da un computer, la
**trasformata di Fourier discreta** (DFT, *Discrete Fourier Transform*) riceve
$N$ campioni $x[0], \dots, x[N-1]$ e restituisce $N$ coefficienti

$$
X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-\,i\,2\pi kn/N}, \qquad k = 0, \dots, N-1 .
$$

La formula si legge così. Per ogni $k$ si considera un'oscillazione che compie
esattamente $k$ periodi negli $N$ campioni, cioè di frequenza $k\,f_s/N$ hertz;
la si confronta con il segnale moltiplicando campione per campione, e si
sommano i prodotti. Se il segnale contiene quell'oscillazione, i prodotti si
rafforzano a vicenda e la somma è grande; se non la contiene, i prodotti si
compensano e la somma resta vicina a zero.

Il fattore $e^{-i\theta} = \cos\theta - i\sin\theta$ contiene insieme un
coseno e un seno della stessa frequenza, e per questo $X[k]$ è un numero
complesso. Il suo modulo $|X[k]|$ indica quanta parte di quella frequenza è
presente nel segnale; il suo angolo, la *fase*, indica in quale punto della
propria oscillazione quella componente si trova. Modulo e angolo sono quelli
dei numeri complessi già incontrati con le {doc}`catene di Markov
</Matematica/catene-di-markov>`.

In pratica la DFT si calcola con la **FFT** (*Fast Fourier Transform*), un
algoritmo che richiede $O(N\log N)$ operazioni invece delle $N^2$ necessarie a
calcolare la somma così come è scritta.

`````{tab} Elementare

Ascolta un accordo al pianoforte: senti più note insieme, eppure il tuo
orecchio riesce a dire quali sono. La trasformata di Fourier fa lo stesso con
un suono qualsiasi: [prende l'onda ingarbugliata e la scompone nelle sue
frequenze pure]{.pt-matita}, e ti dice *quanto* è presente ciascuna. Funziona
come un prisma che separa la luce bianca nei colori dell'arcobaleno: la luce
sembrava una sola, e invece era una somma di colori. Per separare le note, la
trasformata accosta il suono a una nota pura alla volta e guarda quanto le
somiglia: molto, poco o per niente.

Nella scomposizione non si perde nulla. Come i colori rimessi insieme ridanno
la luce bianca, così le frequenze rimesse insieme ridanno esattamente l'onda di
partenza: il contenuto è lo stesso, con tanti numeri quanti erano prima,
scritto in un altro alfabeto. Di ogni nota la trasformata dice due cose: quanta
ce n'è, e in quale punto della propria oscillazione si trova quando il tratto
di suono comincia. Servono tutte e due, perché senza la seconda le note non si
possono rimettere insieme nel modo giusto.

`````

`````{tab} Superiore

L'idea risale a Joseph Fourier (1822): un segnale si può scrivere come somma di
sinusoidi di frequenze diverse. Nel caso discreto le $N$ esponenziali
$\boldsymbol{\phi}_k = \big(e^{\,i\,2\pi kn/N}\big)_{n=0}^{N-1}$, con
$k = 0, \dots, N-1$, sono ortogonali in $\mathbb{C}^N$,

$$
\langle \boldsymbol{\phi}_k, \boldsymbol{\phi}_{k'} \rangle
= \sum_{n=0}^{N-1} e^{\,i\,2\pi (k-k')n/N} = N\,\delta_{kk'},
$$

perché per $k \ne k'$ la somma è una serie geometrica di ragione
$e^{\,i\,2\pi(k-k')/N} \ne 1$, che compie un numero intero di giri e si
annulla. Le esponenziali formano quindi una base, e
$X[k] = \langle \mathbf{x}, \boldsymbol{\phi}_k \rangle$ è la coordinata di
$\mathbf{x}$ lungo la $k$-esima. In altri termini, [la DFT è un cambio di base
ortogonale]{.pt-matita}, a meno del fattore $\sqrt{N}$ (come le basi
ortonormali di {doc}`Ortogonalità e proiezioni
</Matematica/ortogonalita-proiezioni>`). Ne seguono la trasformata inversa,

$$
x[n] = \frac{1}{N}\sum_{k=0}^{N-1} X[k]\, e^{\,i\,2\pi kn/N},
$$

e la conservazione dell'energia (identità di Parseval),
$\sum_n |x[n]|^2 = \frac{1}{N}\sum_k |X[k]|^2$, che giustifica il nome di
*spettro di potenza* dato a $|X[k]|^2$. Per invertire la trasformata servono i
coefficienti complessi, con modulo e fase: i soli moduli non bastano.

Se inoltre $x$ è reale, vale $X[N-k] = \overline{X[k]}$: metà dei coefficienti
ripete l'altra metà, e bastano i primi $\lfloor N/2 \rfloor + 1$, che coprono
le frequenze da $0$ a $f_s/2$. Oltre la frequenza di Nyquist, infatti, lo
spettro di un segnale campionato è la copia speculare di quello sottostante, ed
è lo stesso ripiegamento che produce l'aliasing. Ad esempio, con $N = 400$ a
$16$ kHz si ottengono $201$ righe spaziate di $40$ Hz, da $0$ a $8$ kHz: sono
le righe che `librosa` calcola prima di applicare il banco mel.

`````

## Lo spettrogramma: l'immagine del suono

La trasformata di un intero file ha però un limite: i moduli $|X[k]|$ dicono
*quali* frequenze sono presenti, ma non *quando*. L'informazione sui tempi non
è persa, ma è distribuita nelle fasi di tutti i coefficienti, in una forma che
non si riesce a leggere. Una frase, d'altra parte, è fatta di suoni che
cambiano di continuo, e per riconoscerla conta sapere quando compare ciascuno.

La soluzione consiste nel dividere l'audio in tratti brevi, detti **finestre**
(20–40 millisecondi), calcolare la trasformata di ciascuna e affiancare i
risultati.
È la trasformata di Fourier a finestre brevi, che in letteratura si indica
sempre con la sigla inglese **STFT**, *Short-Time Fourier Transform*. I
risultati, disposti in una tabella, formano lo **spettrogramma**: un'immagine
con il tempo sull'asse orizzontale, la frequenza su quello verticale, e
l'intensità di ciascuna frequenza resa dal colore
({numref}`fig-onda-spettrogramma`).

Si noti che di ogni frequenza l'immagine conserva il modulo, che dice quanta ce
n'è, e scarta la fase. Senza la fase non si può risalire dall'immagine al suono
in modo univoco: per ricostruire il suono la fase va stimata, per esempio per
tentativi successivi con l'algoritmo di Griffin e Lim
{cite}`griffin1984signal`, oppure va generata da una rete addestrata allo
scopo, detta *vocoder*. Per riconoscere un suono la fase non serve; servirà
quando si vorrà produrne uno.

```{figure} ../figures/onda-spettrogramma.svg
:name: fig-onda-spettrogramma
:alt: A sinistra una forma d'onda audio come barre verticali nel dominio del tempo; una freccia la trasforma in uno spettrogramma a destra, una griglia con il tempo in orizzontale, la frequenza in verticale e l'intensità resa da tonalità della palette.
:width: 90%

Dalla forma d'onda allo spettrogramma. La trasformata di Fourier a finestre
(STFT) trasforma il segnale nel tempo in una mappa tempo–frequenza: ogni cella
dice quanta energia c'è a una certa frequenza in un certo istante.
```

Lo spettrogramma non si costruisce in un colpo solo: si riempie una colonna
alla volta, come mostra la {numref}`fig-finestra-spettrogramma`. La finestra
scorre sul segnale a passi regolari, e ogni sua posizione produce una colonna.

```{figure} ../figures/finestra-spettrogramma.svg
:name: fig-finestra-spettrogramma
:alt: In alto la forma d'onda di tre note che salgono una dopo l'altra, con la finestra larga 25 millisecondi ferma sull'ultima posizione; una freccia scende verso lo spettrogramma sottostante, dove ogni posizione della finestra ha lasciato una colonna e la banda scura sale a gradini, di nota in nota.
:width: 92%

Il segnale sono tre note che salgono, una dopo l'altra. La finestra ci scorre
sopra un passo alla volta e a ogni posizione lascia una colonna dello
spettrogramma: è lunga 25 millesimi di secondo e avanza di 10 alla volta, quindi
due finestre vicine coprono in parte lo stesso pezzo di suono, mentre le colonne
che ne escono restano una accanto all'altra. Le note che salgono si vedono come
gradini, un'informazione che la trasformata del file intero non
saprebbe dare.
```

Le finestre che cadono a cavallo fra una nota e l'altra mostrano entrambe le
frequenze. Non si tratta di un difetto del disegno, ma del compromesso su cui
la trasformata a finestre è costruita. Una finestra lunga distingue bene le
frequenze ma localizza male gli istanti, perché al suo interno cadono due note;
una finestra corta fa il contrario. [Nessuna lunghezza è la migliore su tutti e
due i fronti]{.pt-matita}, quindi sceglierla è una decisione di progetto.

Nella figura la finestra è più alta al centro e scende a zero ai bordi, invece
di avere la forma rettangolare che la parola «finestra» farebbe immaginare.
Tagliare di netto un pezzo d'onda creerebbe due gradini artificiali alle
estremità, e la trasformata leggerebbe quei gradini come frequenze che nel
suono non ci sono. Smussando i bordi, il taglio diventa una dissolvenza e il
difetto quasi scompare, mentre ciò che accade ai margini della finestra pesa
meno. La curva più usata a questo scopo si chiama **finestra di
Hann**, dal nome del meteorologo austriaco Julius von Hann, ed è quella della
{numref}`fig-finestra-spettrogramma`.

`````{tab} Elementare

Chi accorda un pianoforte non guarda, ascolta. Tiene il diapason vicino alla
corda del la e aspetta che il suono ondeggi: due note quasi uguali si
rinforzano e si smorzano a turno, e quelle ondate si possono contare. Più le
due note sono vicine, più le ondate sono lente, e più bisogna aspettare per
sentirne una. Chi ha fretta sente una nota sola, e se ne va convinto che le due
note siano uguali.

La finestra ascolta allo stesso modo, e ha lo stesso limite: per stabilire di
quale nota si tratta deve sentirla oscillare più volte, e quel tempo di ascolto
è esattamente l'incertezza sull'istante.

I due lati del compromesso si possono misurare come una dispersione, con la
stessa idea della deviazione standard di {doc}`Probabilità
e statistica </Matematica/probabilita-statistica>`: si guarda di quanto si
allarga la macchia che la finestra lascia nel tempo, e di quanto si allarga
quella che lascia nelle note. Con la finestra da 25 millesimi di secondo la
macchia nel tempo è larga circa 3,5 millesimi, quella nelle note circa 23
oscillazioni al secondo, e il loro prodotto vale $3{,}5 \times 23 = 80{,}5$.

Il valore 23, però, non è la distanza minima fra due note che la finestra
riesce a separare: quella distanza è più grande. Con questa finestra le due
note devono differire di una sessantina di oscillazioni al secondo, cioè fare
un'ondata e mezza dentro i 25 millesimi. Anche così si separano oppure no a
seconda della fase, cioè del punto in cui ciascuna si trova nella propria
oscillazione quando la finestra si apre. Due tasti vicini attorno al la
distano 26 oscillazioni al secondo, e dentro la finestra non fanno nemmeno
un'ondata: restano una macchia sola.

Allunghiamo ora la finestra a 100 millesimi, quattro volte tanto. Le ondate
adesso ci stanno, e i due tasti si separano: fra i due picchi si apre un
avvallamento ben visibile. La macchia nelle note si è ristretta di quattro
volte (23 diviso 4 fa 5,75), quella nel tempo si è allargata di quattro volte
(3,5 per 4 fa 14 millesimi), e il prodotto è rimasto quello di prima:
$14 \times 5{,}75 = 80{,}5$.

Il prodotto resta lo stesso comunque si allunghi o si accorci la finestra.
Cambiando la *forma* della finestra lo si può abbassare di poco, ma non oltre:
esiste una soglia sotto la quale nessuna curva riesce a scendere. Non aiuta
nemmeno far scorrere la finestra a passi più fitti: le colonne diventano più
strette, ma la macchia resta la stessa, soltanto disegnata su più colonne.

`````

`````{tab} Superiore

Formalmente, la STFT di un segnale $\mathbf{x}$, con campioni $x[n]$, è

$$
X[m,k] = \sum_{n} x[n]\, w[n - mH]\, e^{-\,i\,2\pi k(n - mH)/N},
$$

dove $\mathbf{w}$ è la finestra, lunga $N$ campioni, $H$ è il passo (*hop*) di
cui la finestra avanza da una colonna alla successiva, $m$ è l'indice della
colonna e $k$ quello del bin di frequenza. Nella forma periodica usata da
`librosa` e `scipy`, la finestra di Hann è
$w[n] = \tfrac12\big(1 - \cos\frac{2\pi n}{N}\big)$ per $0 \le n < N$. Lo
spettrogramma di potenza è $S[m,k] = |X[m,k]|^2$, ed è la matrice da cui si
ricavano le feature basate sulla scala mel.

Con frequenza di campionamento $f_s$, la trasformata restituisce bin spaziati
di $f_s/N$ hertz e una colonna ogni $H/f_s$ secondi. Sono i passi con cui
*campioniamo* il piano tempo-frequenza, e non vanno confusi con la risoluzione:
infittirli (con lo zero-padding in frequenza, con un $H$ più piccolo nel tempo)
non aggiunge informazione: si limita a interpolare i valori.

La risoluzione effettiva dipende dalla lunghezza della finestra (e, a parità
di forma, soltanto da quella), e ha un limite che nessuna scelta di parametri
può aggirare. Per il parlato la scelta standard è una finestra di 25 ms con un
passo di 10 ms: a 16 kHz corrispondono $N = 400$ campioni e $H = 160$, cioè
`n_fft=400` e `hop_length=160` in `librosa`. La ragione è che i fonemi durano
decine di millisecondi, e una finestra più lunga ne mescolerebbe due.

Se si conoscono modulo e fase, la STFT si può invertire: si antitrasforma ogni
colonna, la si moltiplica di nuovo per la finestra, si sommano i tratti
sovrapposti e si divide per $\sum_m w^2[n - mH]$. Basta che questa somma non si
annulli (la condizione detta NOLA, *nonzero overlap-add*); con la finestra di
Hann e un passo più corto della finestra, all'interno del segnale la somma non
si annulla mai.

Con il solo modulo, cioè con lo spettrogramma, l'inversione è invece un
problema mal posto: si cerca un segnale la cui STFT abbia quel modulo.
L'algoritmo di Griffin e Lim lo cerca alternando una stima della fase e la
ricostruzione che le corrisponde; l'errore non cresce da un'iterazione
all'altra, ma non c'è garanzia di ritrovare il segnale originale
{cite}`griffin1984signal`.

Il compromesso fra le due risoluzioni non dipende dall'algoritmo usato: è una
proprietà matematica, e deriva dalla relazione di indeterminazione di Gabor
(1946), che è l'analogo, per l'analisi di Fourier, del principio di
indeterminazione di Heisenberg,

$$
\sigma_t \cdot \sigma_f \ \geq\ \frac{1}{4\pi},
$$

dove $\sigma_t$ e $\sigma_f$ sono le deviazioni standard dell'energia della
finestra nel tempo e in frequenza. L'uguaglianza vale per la finestra
gaussiana. Per la finestra di Hann il prodotto vale $0{,}0817$, contro il
limite $1/(4\pi) = 0{,}0796$, e resta costante al variare della lunghezza: la
finestra di Hann da 25 ms ha $\sigma_t \approx 3{,}54$ ms e
$\sigma_f \approx 23{,}1$ Hz, quella da 100 ms ha $\sigma_t \approx 14{,}1$ ms
e $\sigma_f \approx 5{,}77$ Hz. Quadruplicare la finestra quadruplica
$\sigma_t$ e divide $\sigma_f$ per quattro, lasciando il prodotto invariato.
Poiché nessuna finestra scende sotto il limite, la lunghezza si sceglie
decidendo quale delle due risoluzioni privilegiare.

`````

Lo spettrogramma è la "parola visibile" di Potter. Nello spettrogramma di una
vocale alcune bande orizzontali sono più intense delle altre: corrispondono
alle frequenze che la bocca e la gola, facendo da cassa di risonanza come il
corpo di una chitarra, rinforzano più di quelle vicine. Queste bande cambiano a
seconda di come si tengono la lingua e le labbra, e per questo distinguono una
"a" da una "i". Si chiamano **formanti** (*formants*), e sono il primo esempio
di una struttura che si vede nell'immagine del suono e non nella forma d'onda.

Un modello può quindi trattare lo spettrogramma come un'immagine a un canale,
ed elaborarlo con le reti convoluzionali o con i Transformer a tessere. C'è
però una riserva, che {doc}`la sezione sulla classificazione
</Audio/classificazione-audio>` riprende: i due assi non si equivalgono, perché
spostare un motivo nel tempo lo lascia uguale, mentre spostarlo in frequenza ne
cambia l'altezza.

## MFCC e la scala mel: ascoltare come un orecchio

Lo spettrogramma contiene molti più numeri di quanti ne servano per distinguere
un suono da un altro: le righe vicine si somigliano molto. Lo si riassume
imitando il modo in cui l'orecchio percepisce i suoni: le differenze che
l'orecchio non coglie vengono scartate. Il riassunto più noto porta la sigla
inglese **MFCC**, da *mel-frequency cepstral coefficients*, cioè «coefficienti
cepstrali in scala mel». I coefficienti sono i numeri del riassunto, e la scala
mel è il modo di riscrivere le frequenze come le percepisce l'orecchio;
l'aggettivo «cepstrale» richiede una spiegazione a parte.

La parola «cepstrale» non è un refuso per «spettrale»: nasce da un gioco di
parole dei ricercatori che negli anni Sessanta inventarono il metodo.
Rovesciarono le prime lettere di *spectrum* (*spec* diventa *ceps*) per
indicare che allo spettro si applica una seconda trasformata, dopo quella di
Fourier. La prima trasformata scompone il suono nelle sue frequenze; la
seconda prende questa scomposizione e ne ricava un riassunto ancora più corto.

`````{tab} Elementare

L'orecchio non misura le frequenze come un righello: distingue benissimo due
note gravi vicine, ma fatica con due note acute altrettanto vicine. La **scala
mel** riscrive le frequenze come le percepisce una persona, anzi come le hanno
percepite delle persone vere: la scala è stata ricavata in laboratorio, facendo
ascoltare dei suoni a un gruppo di ascoltatori, e non tutti hanno risposto allo
stesso modo. Di conseguenza circolano più scale mel, le cui bande non
coincidono, e va detto quale si è usata.

Gli MFCC prendono lo spettrogramma, lo rileggono con questa scala e lo
riassumono in pochi numeri per ogni finestra, di solito 13, che catturano la
"forma" del suono e scartano i dettagli inutili. Il numero 13 non viene da una
legge di natura: negli anni Ottanta funzionava bene sul parlato, ed è rimasto.

Il riassunto serviva a macchine con pochissima memoria e pochissima capacità di
calcolo, e aveva anche un secondo scopo. Quelle macchine trattavano ciascuno
dei 13 numeri separatamente, come se non avesse alcun legame con gli altri, e
per non sbagliare avevano bisogno di numeri che non si somigliassero. Le righe
vicine dell'immagine invece si somigliano molto, e l'ultimo passaggio del
riassunto le rimescola di proposito, finché quella somiglianza scompare.

[Le reti di oggi non hanno questo bisogno, e si fermano un passo
prima]{.pt-matita}: all'immagine riletta come la sente l'orecchio. Il
rimescolamento, anzi, le danneggerebbe: una rete convoluzionale esamina insieme
le righe vicine, come esamina insieme i pixel vicini di una foto, e dopo il
rimescolamento due righe vicine non descrivono più frequenze vicine.

L'immagine a cui si fermano le reti ha un nome che ricorre dappertutto:
**log-mel**. La parte «mel» indica la riscrittura delle frequenze come le sente
l'orecchio. La parte «log» applica la stessa idea alle *intensità*: fra un
sussurro e un concerto l'energia del suono cambia di cento milioni di volte, e
nella stessa immagine il sussurro scomparirebbe sotto il concerto. Allora le
intensità si schiacciano, in modo che passare da 1 a 10 conti quanto passare da
10 a 100 e da 100 a 1.000.

È lo stesso principio dei decibel, la scala con cui si misurano i rumori: ogni
volta che l'energia si moltiplica per dieci si salgono dieci gradini, e cento
milioni, che sono otto moltiplicazioni per dieci, corrispondono a ottanta
gradini. Tanti ne separano i 30 decibel di un sussurro dai 110 di un concerto.

`````

`````{tab} Superiore

La conversione da hertz a mel comprime le alte frequenze in modo logaritmico.
Le formule in uso però sono più d'una, perché la scala mel è un'interpolazione
di dati sperimentali di ascolto e non una legge fisica. La scala nasce dagli
esperimenti di Stevens, Volkmann e Newman
{cite}`stevens1937scale`, che chiesero a degli ascoltatori di dividere a metà
l'altezza percepita di un tono, e fissarono il riferimento in modo che un tono
di 1000 Hz valesse 1000 mel. La formula più diffusa, proposta da Makhoul e
Cosell nel 1976, resa popolare dal manuale di O'Shaughnessy (1987) e adottata
dal toolkit HTK, è

$$
f_{\text{mel}} = 2595\,\log_{10}\!\Big(1 + \frac{f}{700}\Big),
$$

mentre l'implementazione di Slaney, che `librosa` usa per impostazione
predefinita, mantiene la scala lineare sotto 1 kHz e logaritmica sopra. Le due
formule danno bande diverse: con i parametri dell'esempio in `librosa`
($f_s = 16$ kHz, 40 bande) la decima banda è centrata a 594 Hz con la formula
HTK e a 736 Hz con quella di Slaney, il 24 % più in alto. I centri si
ricavano da `librosa.mel_frequencies(n_mels=42, fmax=8000, htk=…)[1:-1]`,
perché per 40 bande triangolari servono 42 frequenze, e le due estreme sono
bordi e non centri.

Quando si confrontano due sistemi questa differenza va dichiarata, ed è per
questo che l'esempio passa `htk=True`: i centri delle bande diventano così
quelli della formula di HTK, che rispetta il riferimento,
$2595\log_{10}(1 + 1000/700) \approx 1000$. L'altezza dei triangoli resta
invece quella di Slaney, perché `librosa` normalizza ogni filtro per la sua
area anche con `htk=True` (`norm="slaney"` è il valore predefinito), mentre HTK
non normalizza: per riprodurre HTK fedelmente va passato anche `norm=None`.

La catena di calcolo degli MFCC {cite}`davis1980comparison` parte dallo
spettro di potenza $S[m,k]$ di una colonna della STFT e procede in tre passi.
Nel primo, un banco di $J$ filtri triangolari $H_j[k]$, con i centri spaziati
uniformemente sulla scala mel, raccoglie l'energia dello spettro banda per
banda: $E_j = \sum_k H_j[k]\,S[m,k]$.

Nel secondo passo, il logaritmo delle energie di banda, $\log E_j$, imita la
percezione dell'intensità secondo la scala dei decibel. Per una potenza $P$
rispetto a un riferimento $P_0$ il livello è $10\log_{10}(P/P_0)$ dB; per
un'ampiezza $A$, che entra nella potenza al quadrato, è $20\log_{10}(A/A_0)$.
La funzione `librosa.power_to_db` applica la prima formula allo spettrogramma
di potenza, con `ref` al posto di $P_0$. Nel terzo passo, infine, una
**trasformata coseno discreta** (*discrete cosine transform*, DCT-II),

$$
c_i = \sum_{j=1}^{J} \log E_j\,\cos\!\Big[\frac{\pi i}{J}\Big(j - \frac{1}{2}\Big)\Big],
$$

decorrela le bande e concentra l'informazione nei primi coefficienti; `librosa`
ne usa la versione normalizzata, che cambia soltanto un fattore di scala. Si
tengono i primi $\sim 13$ coefficienti, includendo o no, secondo la
convenzione, $c_0$, che è proporzionale all'energia logaritmica media della
colonna. Sono le feature classiche dei sistemi precedenti al deep learning,
basati su modelli di Markov nascosti (HMM).

Senza conoscerne la storia, la DCT sembra un accorgimento di buon senso, valido
in ogni caso. In realtà serviva a uno scopo preciso e legato alla sua epoca. I
sistemi GMM-HMM modellavano ogni stato con gaussiane a covarianza diagonale,
per contenere il costo e per la scarsità di dati, e una covarianza diagonale
su feature correlate è un modello sbagliato. Le bande mel si sovrappongono, e
quindi sono fortemente correlate: decorrelarle rendeva lecito il modello
diagonale.

Con le reti profonde quell'ipotesi è caduta, e con essa la ragione della DCT:
[una rete non chiede feature scorrelate, e la DCT anzi la
danneggia]{.pt-matita}, perché mescolando tutte le bande in ogni coefficiente
distrugge la località in frequenza su cui lavora una convoluzione. Per questo,
dagli anni Dieci, si è tornati allo spettrogramma log-mel grezzo, mentre i 13
MFCC sono rimasti una feature d'archivio, ancora comoda dove serve un vettore
piccolo (HuBERT li usa proprio per il primo raggruppamento).

Da qui le strade si dividono, secondo ciò che il modello deve produrre. I
modelli che prevedono un'etichetta o del testo partono dal log-mel, come AST,
che ne usa 128 bande, o Whisper, che ne usa 80, e 128 nelle versioni più
recenti. I modelli che generano *suono* lavorano invece sui campioni, oppure ci
ritornano con una rete addestrata apposta (un *vocoder*), perché il log-mel
scarta la fase necessaria a ricostruire l'onda. Chi vuole imparare tutto dai
dati, infine, sceglie comunque i campioni, e allora è la rete stessa a
costruire il banco di filtri che altrimenti si progetta a mano.

`````

## Perché queste feature aiutano il modello

La forma d'onda grezza è enorme, con decine di migliaia di numeri al secondo,
ed è piena di variazioni che non contano per riconoscere un suono, come il
volume a cui la frase è stata registrata o uno scarto di due millesimi di
secondo sul suo inizio. Lo spettrogramma log-mel elimina una parte di queste
variazioni, ciascuna per una ragione precisa.

Uno scarto nel tempo più corto della finestra cambia quasi soltanto le fasi, e
le fasi nell'immagine non ci sono più. Un cambio di volume moltiplica tutte le
energie per lo stesso fattore, e dopo il logaritmo diventa una costante sommata
a tutti i valori dell'immagine, che una rete compensa facilmente. La scala mel,
infine, riduce il numero di righe e conserva la risoluzione dove l'orecchio la
usa. [Il modello parte così da una descrizione più piccola e più
stabile]{.pt-matita}. Non tutte le variazioni inutili però scompaiono: il
rumore di fondo della stanza resta nell'immagine, sommato al suono, e
separarlo è compito del modello.

I sistemi più recenti tendono a imparare le feature direttamente dai dati. È il
caso di wav2vec 2.0 {cite}`baevski2020wav2vec`, che impara dall'onda grezza
senza etichette, e di Whisper {cite}`radford2022robust`, il riconoscitore
vocale di OpenAI descritto nella {doc}`sezione sui modelli di riconoscimento
</SpeechRecognition/modelli-asr>`. Questi sistemi però non partono dal nulla:
Whisper, per esempio, riceve in ingresso proprio uno spettrogramma log-mel. La
scala mel, ispirata all'orecchio umano, resta il punto di partenza più diffuso
anche nei sistemi di deep learning.

Con questi sistemi cambia chi sceglie le feature. Fin dal {doc}`capitolo sul
machine learning </MachineLearning/overview>` le feature erano *scelte da noi*:
qualcuno decideva quali numeri estrarre da ogni esempio, e quella decisione era
metà del lavoro. D'ora in poi saranno quasi sempre *imparate dalla rete*, che
ricava da sé i numeri che le servono. L'oggetto, cioè i numeri che descrivono
un esempio, resta lo stesso.

## In pratica

Con la libreria `librosa` l'intera catena, dall'onda allo spettrogramma mel e
agli MFCC, si scrive in poche righe.

```python
import numpy as np
import librosa

# Con un file vero basterebbe una riga:
#     y, sr = librosa.load("frase.wav", sr=16000)
# Qui l'onda la costruiamo: tre secondi a 16.000 misure al secondo (lo
# standard per la voce), una nota a 220 Hz con un'armonica a 660 Hz, che si
# gonfia e si sgonfia quattro volte al secondo come le sillabe di una frase.
sr = 16000
t = np.arange(3 * sr) / sr
inviluppo = 0.5 * (1 + np.sin(2 * np.pi * 4 * t))
nota = np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 660 * t)
y = (0.4 * inviluppo * nota).astype(np.float32)

# spettrogramma mel: 40 bande, finestre da 25 ms ogni 10 ms
# htk=True sceglie una delle due scale mel in circolazione: danno bande
# diverse, quindi qual e' delle due va sempre dichiarato
S = librosa.feature.melspectrogram(
    y=y, sr=sr, n_fft=400, hop_length=160, n_mels=40, htk=True
)
# intensita' schiacciate (la parte "log" del log-mel): i suoni deboli
# tornano visibili accanto a quelli forti
S_db = librosa.power_to_db(S, ref=S.max())

# 13 coefficienti MFCC per ogni finestra temporale: il riassunto piu' corto,
# calcolato DALLA S_db appena ottenuta
mfcc = librosa.feature.mfcc(S=S_db, n_mfcc=13)

# lo stesso riassunto chiesto partendo dall'onda: librosa rifa' lo
# spettrogramma da capo con i propri default (n_fft=2048, hop_length=512)
mfcc_da_capo = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

print("log-mel:        ", S_db.shape)           # (bande, colonne)
print("MFCC da S_db:   ", mfcc.shape)           # (coefficienti, colonne)
print("MFCC dall'onda: ", mfcc_da_capo.shape)
```

```text
log-mel:         (40, 301)
MFCC da S_db:    (13, 301)
MFCC dall'onda:  (13, 94)
```

Le prime due matrici hanno lo stesso numero di colonne, 301: tre secondi con
una colonna ogni 10 millisecondi danno 300 colonne, più una, perché `librosa`
centra la prima finestra sull'istante zero. Le due matrici sono anche
allineate finestra per finestra, dato che gli MFCC sono calcolati proprio
dallo spettrogramma log-mel: per questo si possono affiancare e fornire
insieme al modello.

La terza riga dell'uscita mostra che cosa succede chiamando `mfcc(y=...)`
invece di `mfcc(S=...)`: `librosa` ricalcola lo spettrogramma con il suo passo
predefinito, una colonna ogni 512 campioni, e le colonne diventano 94, su un
asse dei tempi diverso da quello delle altre due matrici. Affiancarle darebbe
un errore di dimensione; e se per caso le lunghezze coincidessero, il risultato
sarebbe ancora più grave: due matrici affiancate senza errori, che però
descrivono istanti diversi.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Per un computer un suono è una lunghissima lista di numeri: la posizione
  della membrana del microfono, annotata migliaia di volte al secondo come fa
  un sismografo con una scossa. Ognuna di queste annotazioni è un campione.
- La frequenza è il numero di volte al secondo in cui qualcosa oscilla, e si
  misura in hertz: a una frequenza alta corrisponde un suono acuto, a una bassa
  un suono grave. Non va confusa con la frequenza di campionamento, che dice
  quante volte al secondo *noi* misuriamo.
- Bisogna misurare più del doppio delle volte rispetto alla vibrazione più
  rapida che vogliamo catturare: sotto quella soglia una nota troppo acuta si
  traveste da una più grave, come la ruota che nei film sembra girare al
  contrario. Per questo, prima di misurare, le note troppo acute si tolgono
  con un filtro.
- La trasformata di Fourier è il prisma che scompone l'onda nelle sue
  frequenze pure; applicata a tante finestre brevi, una dopo l'altra, dà lo
  spettrogramma, l'immagine del suono (il tempo in orizzontale, le frequenze in
  verticale). L'immagine però conserva di ogni frequenza soltanto quanta ce
  n'è, e non il punto della propria oscillazione in cui si trovava (la fase):
  per tornare dall'immagine al suono quel punto va indovinato, o fatto
  inventare a una rete addestrata apposta.
- Le finestre non possono essere insieme corte e precise sulle note:
  allungarle di quattro volte fa guadagnare quattro volte in precisione sulle
  note e perdere quattro volte sugli istanti, e il prodotto delle due
  imprecisioni resta lo stesso. La lunghezza si sceglie in base a quale delle
  due imprecisioni si preferisce subire.
- La scala mel e gli MFCC rileggono l'immagine come la sente un orecchio
  (preciso sui suoni gravi, approssimativo sugli acuti) e la riassumono in
  pochi numeri per finestra: i dati sono meno, ma sono quelli che contano,
  e il compito del modello diventa più facile.
- I modelli di oggi però si fermano un passo prima: prendono l'immagine
  riletta come la sente l'orecchio (lo spettrogramma log-mel, che schiaccia
  anche le intensità) e saltano il riassunto finale. Quel riassunto serviva a
  macchine con molta meno memoria, che per di più trattavano ogni numero
  separatamente e avevano bisogno di numeri che non si somigliassero. A una
  rete non serve, e anzi il rimescolamento le confonde le righe vicine, che
  sono proprio ciò su cui lavora.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un suono digitale è una sequenza di numeri, $x[n] = x(nT_s)$, che descrive
  l'ampiezza nel tempo: si ottiene campionando il tempo e quantizzando
  l'ampiezza (PCM a 16 bit).
- Per un segnale in banda base il teorema di Nyquist richiede
  $f_s > 2 f_{\max}$: sotto questa soglia compare l'aliasing, e serve un
  filtro passa-basso *prima* di campionare.
- La trasformata di Fourier porta dal tempo alle frequenze. La DFT è un cambio
  di base ortogonale, invertibile se si conoscono modulo e fase, e si calcola
  con la FFT in $O(N\log N)$; per un segnale reale bastano
  $\lfloor N/2\rfloor + 1$ coefficienti. Applicata a finestre brevi (STFT)
  produce lo spettrogramma, che conserva il solo modulo: dallo spettrogramma si
  risale a un segnale plausibile (con Griffin e Lim, o con un vocoder), ma non
  in modo univoco all'originale.
- La finestra impone un limite che nessuna scelta di parametri aggira:
  $\sigma_t \cdot \sigma_f \ge 1/(4\pi)$ (Gabor, 1946). Per una finestra di
  Hann il prodotto vale $0{,}0817$ a ogni lunghezza: raddoppiare la finestra
  dimezza $\sigma_f$ e raddoppia $\sigma_t$, lasciando il prodotto invariato.
- La scala mel è un adattamento a dati percettivi e non una legge fisica:
  esiste più di una formula (HTK e Slaney), le formule danno bande diverse, e
  quindi la scelta va dichiarata.
- Gli MFCC (banco di filtri, logaritmo, DCT, primi $\sim 13$ coefficienti)
  sono una feature d'archivio: la DCT serviva a rendere lecita la covarianza
  diagonale delle GMM, e con le reti profonde quell'ipotesi è caduta. I
  modelli che producono un'etichetta o del testo partono dal log-mel grezzo;
  quelli che producono suono lavorano sui campioni, o ci tornano con un
  vocoder, perché il log-mel scarta la fase.
```

`````

Con lo spettrogramma log-mel un suono è diventato un'immagine a un canale, e
da qui parte {doc}`Riconoscere i suoni </Audio/classificazione-audio>`, con
una domanda che nell'audio si pone di continuo: che cosa rispondere quando
nella stessa clip suonano dieci cose insieme.

---
titolo_ricerca: "Geometria e profondità: stereo, flusso e SLAM"
descrizione: "Come ricavare dove sono le cose da una o più immagini:
  corrispondenze, vincolo epipolare, disparità, flusso ottico, structure from
  motion e SLAM."
---
# Dove sono le cose: geometria, corrispondenze e profondità

Nei primi decenni del Quattrocento, sulla piazza del Duomo di Firenze, Filippo
Brunelleschi fece un esperimento che nessuno aveva mai tentato. Su una tavoletta
di mezzo braccio di lato (una trentina di centimetri) aveva dipinto il
Battistero di San Giovanni, compresi gli intarsi di marmo, e nella tavoletta
aveva praticato un foro passante. A raccontarlo, decenni dopo, è il suo biografo
Antonio Manetti, che aveva avuto in mano quella tavoletta.

L'esperimento si svolgeva così. Ti metti dentro il portale del Duomo, nello
stesso punto da cui Brunelleschi aveva dipinto, con il Battistero davanti. Tieni
la tavoletta a un palmo dall'occhio, ma girata: il dipinto è rivolto dalla parte
opposta alla tua, e tu ne vedi solo il retro. Accosti l'occhio al foro e guardi
attraverso, e dall'altra parte c'è il Battistero vero. Con l'altra mano sollevi
uno specchietto davanti alla tavoletta, a un braccio di distanza: adesso,
attraverso il foro, vedi il riflesso del dipinto che gli sta di fronte, e il
Battistero vero è scomparso. Se togli lo specchio ricompare il Battistero vero,
se lo rimetti ricompare il dipinto: le due immagini sono identiche. La parte
alta della tavoletta, dove sarebbe stato il cielo, era ricoperta d'argento
brunito, in modo che nel riflesso si vedessero passare le nuvole vere.

La tavoletta è andata perduta e la conosciamo soltanto da quel racconto, ma
resta la più antica dimostrazione sperimentale della prospettiva lineare di cui
si abbia notizia. L'esperimento mostrava che bastano un punto di vista e un
foro perché il mondo tridimensionale si proietti su una superficie piatta in un
modo prevedibile e calcolabile. Nel 1435 Leon Battista Alberti ne scrisse le
regole nel *De pictura*, e la prospettiva lineare diventò una tecnica che si
poteva insegnare.

Il foro di Brunelleschi ha la stessa geometria del modello di fotocamera che si
usa ancora oggi. L'obiettivo di vetro di un telefono non cambia questa
geometria: il suo compito è far entrare più luce di quanta ne passerebbe da un
foro grande come una capocchia di spillo. I raggi che passano per il centro
dell'obiettivo, inoltre, non vengono deviati, e per questo quel centro svolge il
ruolo del foro.

Il foro, però, comporta un problema di fondo. Per indicare la posizione di un
punto del mondo servono tre numeri: quanto sta a destra, quanto in alto e quanto
lontano. Per indicare un punto sulla foto ne bastano due, la riga e la colonna
del suo pixel. La proiezione, quindi, perde un numero per ogni punto, e il
numero che perde è la distanza.

Riconoscere *che cosa* c'è in un'immagine, e dove si trova nel piano della foto,
non basta a dire dove si trova nello spazio. Questa seconda domanda è più
difficile di quanto sembri: il numero che servirebbe è proprio la distanza, che
nell'immagine non c'è più, e nessuna analisi dell'immagine, per quanto accurata,
la può ritrovare.

## La proiezione perde una dimensione

Cominciamo da come un punto del mondo diventa un pixel.

`````{tab} Elementare

Una scatola chiusa ha un foro piccolissimo su una faccia e un foglio sulla
faccia opposta. La luce che parte da un punto della scena può entrare solo
attraverso il foro, e colpisce il foglio in un solo posto. A ogni punto del
mondo corrisponde così il suo pixel, ed è per questo che la foto assomiglia alla
scena.

Questa corrispondenza, però, vale in un senso solo. Da un punto del mondo si
ricava il suo pixel, ma da un pixel non si ricava il punto del mondo: tutti i
punti allineati con il foro, quello vicino e quello dieci metri più in là,
colpiscono esattamente lo stesso posto sul foglio. Per questo nelle foto ricordo
si può "reggere" la Torre di Pisa con una mano. La mano è vicina e la torre è
lontana, ma viste dall'obiettivo stanno sulla stessa linea, e nella foto non
resta traccia della differenza.

Un oggetto piccolo e vicino e uno grande e lontano, quindi, producono lo stesso
pixel. [La distanza non è nascosta nell'immagine: è andata perduta nel momento
dello scatto]{.pt-matita}. Per recuperarla bisogna aggiungere un'informazione
che viene da fuori, e i modi sono tre: guardare la scena da un secondo punto di
vista, muoversi e osservare come scorrono le cose, oppure usare ciò che si sa di
com'è fatto il mondo.

`````

`````{tab} Superiore

Consideriamo il modello **stenopeico** (*pinhole*). Un punto
$\mathbf{p} = (X, Y, Z)$, espresso nel sistema di riferimento della fotocamera,
si proietta sul piano immagine nel punto

$$
u = f\,\frac{X}{Z} + c_x, \qquad v = f\,\frac{Y}{Z} + c_y,
$$

dove $f$ è la lunghezza focale espressa in pixel e $(c_x, c_y)$ è il **punto
principale**, cioè il punto in cui l'asse ottico interseca il sensore. Per
rendere lineare la proiezione si usano le coordinate omogenee:

$$
\tilde{\mathbf{u}} \sim \mathbf{K}\,[\mathbf{R} \mid \mathbf{t}]\,
\tilde{\mathbf{p}}, \qquad
\mathbf{K} = \begin{pmatrix} f & 0 & c_x \\ 0 & f & c_y \\ 0 & 0 & 1
\end{pmatrix},
$$

dove la matrice $\mathbf{K}$ raccoglie i parametri intrinseci, che descrivono
com'è fatta la fotocamera, e $[\mathbf{R} \mid \mathbf{t}]$ i parametri
**estrinseci**, che descrivono dove si trova e come è orientata. Il simbolo
$\sim$ indica che l'uguaglianza vale a meno di un fattore di scala; per tornare
alle coordinate in pixel si divide per la terza componente.

È questa divisione a distruggere l'informazione. La mappa
$(X,Y,Z) \mapsto (u,v)$ non è invertibile, perché i punti che finiscono nello
stesso pixel formano l'intera semiretta uscente dal centro ottico: $\mathbf{p}$
e $\lambda \mathbf{p}$, con $\lambda > 0$, sono indistinguibili. In altri
termini, [un'immagine determina una direzione per ogni pixel, mai una
posizione]{.pt-matita}.

Le fotocamere reali introducono due complicazioni, che in pratica si misurano e
si correggono. La prima è la **distorsione dell'obiettivo**, che incurva le
rette soprattutto verso i bordi dell'immagine e si modella con pochi
coefficienti radiali e tangenziali.

La seconda riguarda i valori dei pixel. I numeri scritti nel file non sono
proporzionali alla luce entrata, perché fra le due grandezze si interpone una
codifica **gamma**, che per sRGB vale in prima approssimazione
$I_{\text{file}} \approx I_{\text{luce}} ^{1/2{,}2}$. Questa codifica ha una
conseguenza pratica che va ben oltre la geometria: calcolare medie, sfocare o
comporre immagini sui valori codificati è sbagliato in senso fisico, e queste
operazioni vanno eseguite dopo aver riportato i valori in scala lineare
{cite}`szeliski2022computer`.

`````

Prima di qualunque misura sulla scena bisogna conoscere la fotocamera, e le
grandezze da misurare sono tre. La prima è l'ingrandimento, cioè il numero di
pixel che occupa nella foto un oggetto largo un metro posto a un metro di
distanza. Questa grandezza si chiama **focale** e dipende dall'obiettivo; la
distanza va specificata perché lo stesso oggetto, se è più lontano, occupa meno
pixel. La seconda è la posizione del punto in cui l'asse dell'obiettivo incontra
il sensore. Ci si aspetterebbe di trovarlo al centro della foto, ma in pratica
non ci si trova quasi mai, perché sensore e lente vengono incollati da una
macchina che lavora con una sua tolleranza. La terza, infine, è quanto
l'obiettivo incurva le linee rette, un effetto che si vede soprattutto ai bordi.

Queste grandezze, prese insieme, descrivono com'è fatta la fotocamera, e si
chiamano i suoi **parametri intrinseci**. La procedura che li ricava si chiama
**calibrazione**: si mostra alla fotocamera un oggetto di cui si conoscono le
misure, di solito una scacchiera stampata, e si osserva come appare deformato
nella foto. Senza i parametri intrinseci le coordinate dei pixel non si
traducono in direzioni, e quindi nessuna delle ricostruzioni che seguono può
dare una risposta metrica, fedele agli angoli e alle proporzioni. Per ottenere
le distanze in metri, poi, serve in più una lunghezza nota, come la distanza fra
i due obiettivi di una telecamera stereo.

## Trovare la stessa cosa in due foto

Poiché una foto sola non basta, se ne usano due. Prima, però, bisogna risolvere
un problema che sembra banale e non lo è, la ricerca delle **corrispondenze**:
stabilire quale punto della prima foto corrisponde a quale punto della seconda.

`````{tab} Elementare

Prendi due fotografie della stessa piazza, scattate da due posizioni diverse, e
prova a indicare in entrambe lo stesso spigolo della stessa finestra. Tu ci
riesci in un secondo; un programma no. Per il programma le due immagini sono due
griglie di numeri, e quei numeri sono cambiati tutti, perché sono cambiati il
punto di vista, la luce e forse l'ora del giorno.

La soluzione trovata negli anni Ottanta e Novanta si compone di tre passaggi. Il
primo è scegliere i punti facili da ritrovare, perché non tutti lo sono allo
stesso modo. Un pezzetto di cielo azzurro, per esempio, non serve a
niente: le sue parti si somigliano tutte, e nella seconda foto un pezzetto di
cielo vale l'altro.

Il bordo di un tetto va meglio, ma solo a metà. Se il pezzetto che stai
guardando scivola in su o in giù te ne accorgi subito, perché il bordo esce dal
pezzetto; se invece scivola lungo il tetto non te ne accorgi affatto, perché in
quella direzione il bordo resta uguale a sé stesso. Il punto adatto è uno
spigolo, dove due bordi si incontrano: in qualunque direzione lo si sposti,
qualcosa cambia.

Nel secondo passaggio ogni punto scelto riceve una piccola scheda segnaletica,
costruita in modo che non cambi se l'immagine viene ingrandita, ruotata o
schiarita. Per accoppiare i punti delle due foto si confrontano poi le loro
schede.

Il terzo passaggio scarta gli accoppiamenti sbagliati, che ci saranno di
sicuro: ne basta uno solo, se è molto sbagliato, per rovinare un calcolo che fa
la media di tutti gli accoppiamenti.

Il rimedio si chiama **consenso**. Ciò che si cerca è la regola che dice dove
deve cadere, nella seconda foto, il punto corrispondente a ciascun punto della
prima, e che dipende da com'è fatta ciascuna fotocamera e dalla loro posizione
reciproca. Invece di usare tutti
gli accoppiamenti, se ne estraggono a caso quanti bastano a fissare quella
regola, si calcola la regola che ne risulta e si conta quanti altri
accoppiamenti la rispettano, entro uno scarto stabilito in anticipo.
L'operazione si ripete centinaia di volte, e alla fine si tiene la regola che ha
più sostenitori. [Gli accoppiamenti sbagliati non si accordano fra loro su
nessuna regola, e restano esclusi]{.pt-matita}.

Quel «quanti bastano» va preso alla lettera, perché ogni accoppiamento in più da
estrarre fa crescere di molto i tentativi necessari. La regola ha sette numeri
liberi e ogni accoppiamento ne fissa uno, quindi ne servono sette. Se metà degli
accoppiamenti è sbagliata, un gruppo di sette accoppiamenti estratti a caso è
tutto corretto una volta su centoventotto; un gruppo di otto, una volta su
duecentocinquantasei. Con gruppi di otto, quindi, per avere la stessa fiducia
nel risultato serve il doppio dei tentativi.

`````

`````{tab} Superiore

La soluzione classica al problema delle corrispondenze ha tre componenti,
ciascuno con un nome preciso e una data.

**Il rilevatore.** Harris e Stephens (1988) propongono un rilevatore di angoli
basato sulla matrice di autocorrelazione dei gradienti in un intorno del punto,

$$
\mathbf{M} = \sum_{\mathcal{W}} \begin{pmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2
\end{pmatrix},
$$

dove $I_x$ e $I_y$ sono le derivate parziali dell'immagine e la somma si estende
ai pixel di una finestra $\mathcal{W}$ attorno al punto, di solito con pesi
gaussiani. Il rilevatore cerca i punti in cui entrambi gli autovalori sono
grandi, perché lì l'immagine varia in ogni direzione, come accade in un angolo.
Li distingue così dai punti in cui uno solo degli autovalori è grande, che
stanno su un bordo e sono ambigui lungo la sua direzione
{cite}`harris1988combined`.

Il contributo dell'articolo consiste nel fare questa distinzione senza calcolare
gli autovalori. La risposta
$R = \det(\mathbf{M}) - k\,\mathrm{tr}(\mathbf{M})^2$ (con $k \approx 0{,}04$)
fornisce infatti la stessa indicazione con quattro moltiplicazioni e nessuna
radice quadrata, perché $\det(\mathbf{M}) = \lambda_1\lambda_2$ e
$\mathrm{tr}(\mathbf{M}) = \lambda_1 + \lambda_2$. Il criterio basato
direttamente su $\min(\lambda_1, \lambda_2)$ è invece la variante di Shi e
Tomasi (1994), ed è un rilevatore diverso.

**Il descrittore.** SIFT, proposto da David Lowe, cerca gli estremi di una
differenza di gaussiane su più scale, e ne ricava la posizione e la scala di
ciascun punto. Gli assegna poi un'orientazione dominante e costruisce un vettore
normalizzato di 128 numeri, formato da istogrammi di gradienti orientati.
L'invarianza alla scala e alla rotazione si ottiene per costruzione, la
robustezza alle variazioni di illuminazione con la normalizzazione
{cite}`lowe2004distinctive`.

**La stima robusta.** RANSAC, di Fischler e Bolles (1981), estrae a caso il
numero minimo di corrispondenze necessario a determinare il modello: quattro per
un'omografia[^omografia], sette per la matrice fondamentale, che ha sette gradi
di libertà, oppure cinque per la matrice essenziale se le fotocamere sono
calibrate. Conta poi gli *inlier*, le corrispondenze che rispettano il modello
entro una soglia, e ripete il procedimento.

Siano $w$ la frazione di corrispondenze corrette e $s$ il numero di
corrispondenze richiesto dal modello. La probabilità di aver estratto, in $N$
tentativi, almeno un campione composto da sole corrispondenze corrette è
$1 - (1 - w^s)^N$, e $N$ si sceglie in modo che questa probabilità raggiunga il
valore desiderato {cite}`fischler1981random`. [Il minimo conta perché $s$ sta
all'esponente]{.pt-matita}. Ad esempio, con $w = 0{,}5$ e una probabilità
obiettivo di $0{,}99$, servono circa $1177$ tentativi con $s = 8$, $588$ con
$s = 7$ e $146$ con $s = 5$. Usare dentro RANSAC l'algoritmo a otto punti, come
si legge spesso, raddoppia quindi il numero di campioni necessari.

`````

I tre componenti sono stati progettati a mano in vent'anni di lavoro: il
**rilevatore** sceglie i punti facili da ritrovare, il **descrittore** li
descrive in modo che la descrizione non cambi al variare dell'immagine, e la
stima robusta scarta gli accoppiamenti sbagliati. Nel riconoscimento degli
oggetti si è smesso di scrivere le regole e si è cominciato a farle imparare
alle reti; nella ricerca delle corrispondenze il passaggio è avvenuto solo a
metà. Esistono infatti rilevatori e descrittori appresi, addestrati apposta a
ritrovare gli stessi punti in fotografie diverse.
I descrittori progettati a mano, però, restano il punto di partenza di strumenti
di ricostruzione molto usati {cite}`schoenberger2016structure`, e gli
accoppiamenti sbagliati si scartano ancora con il consenso.

La geometria, invece, non è cambiata. Le formule che legano due fotografie della
stessa scena furono dimostrate fra il 1981 e i primi anni Novanta, e si usano
ancora oggi identiche, perché sono teoremi e non regole empiriche che funzionano
più o meno bene.

## Il vincolo epipolare: da un piano a una retta

Cercare le corrispondenze senza alcun vincolo sarebbe proibitivo, perché ogni
pixel della prima immagine andrebbe confrontato con tutti i pixel della seconda.
Con un milione di pixel per immagine i confronti sarebbero mille miliardi, e per
questo si dice che il costo è *quadratico*: se i pixel raddoppiano, il lavoro
quadruplica. Una proprietà geometrica, però, permette di cercare lungo una sola
linea invece che su tutta la superficie della seconda immagine, e così riduce la
ricerca di una dimensione, da un piano a una retta.

```{figure} ../figures/vincolo-epipolare.svg
:name: fig-vincolo-epipolare
:alt: "In alto due immagini affiancate: nella sinistra un solo punto evidenziato, nella destra una retta tratteggiata con tre punti candidati sopra. In basso lo schema che lo spiega: dal centro ottico della prima fotocamera parte un raggio, e tre punti a profondità crescente lungo quel raggio proiettano nella seconda fotocamera in tre posizioni diverse ma allineate."
:width: 92%

Un punto nella prima immagine non corrisponde a un punto nella seconda, ma a
una retta. Tutti i punti del raggio che esce dal foro della prima
fotocamera (il suo **centro ottico**) danno lo stesso pixel a sinistra; a
destra cadono in posti diversi, e allineati.
```

`````{tab} Elementare

Nella {numref}`fig-vincolo-epipolare` hai scelto un pixel nella foto di
sinistra. Il punto del mondo che l'ha prodotto sta da qualche parte lungo un
raggio: potrebbe essere a due metri o a venti, e la foto non lo dice. Adesso
però pensa a come appare quel raggio visto dalla seconda fotocamera.

Un raggio è una retta nello spazio, e nella foto di una scatola a foro una retta
resta una retta. Lo si vede nei binari: la prospettiva li fa convergere, ma
nella foto ciascuna rotaia è ancora dritta. Il motivo è che tutti i punti della
retta e il foro della seconda fotocamera stanno su uno stesso piano, come una
lastra di vetro che passa per il foro, e quel piano incontra il foglio sul fondo
della scatola lungo una linea dritta.

Se in certe foto le linee si incurvano ai bordi, a piegarle sono i difetti
dell'obiettivo reale: è la distorsione che la calibrazione della fotocamera
serve a correggere.

Il punto che cerchi nella seconda foto, quindi, qualunque sia la sua profondità
vera, sta su una retta ben precisa, che si può calcolare in anticipo conoscendo
com'è fatta ciascuna fotocamera e la loro posizione reciproca. Questa retta si
chiama **retta
epipolare**, e l’*epipolo* da cui prende il nome è il punto in cui ciascuna
fotocamera vedrebbe l'altra. [Non devi cercare in tutta l'immagine, ma solo
lungo quella retta]{.pt-matita}.

Questo passaggio rende praticabile tutto il resto, perché i candidati da
esaminare scendono da milioni a qualche centinaio. La riduzione, inoltre, si
deve a una legge geometrica, che vale sempre e per qualsiasi scena, e non a un
modello di come sono fatte le cose.

La stessa legge si può usare anche nel verso opposto. Se le fotocamere sono
calibrate, da un numero sufficiente di coppie di punti corrispondenti si ricava
la loro posizione reciproca: di quanto è ruotata la seconda rispetto alla prima,
e in quale direzione si è spostata. Le foto da sole, invece, non dicono di
quanto si sia spostata, e quindi la scala va fissata con un'informazione che
viene da fuori.

`````

`````{tab} Superiore

Il piano che contiene i due centri ottici e il punto $\mathbf{p}$ si chiama
**piano epipolare**, e la sua intersezione con ciascun piano immagine è la retta
epipolare di quell'immagine. Tutte le rette epipolari di un'immagine passano per
uno stesso punto, l’**epipolo**, che è la proiezione dell'altro centro ottico e
può cadere anche fuori dall'immagine.

L'epipolo va all'infinito quando la **base**, cioè il segmento che unisce i due
centri ottici, è parallela al piano immagine. È il caso della coppia stereo
affiancata, e per questo rettificare una coppia di immagini significa mandare
gli epipoli all'infinito lungo l'orizzontale e allineare le righe delle due
immagini. Il parallelismo fra gli assi ottici, invece, non è la condizione che
decide: due fotocamere con assi perfettamente paralleli che si spostano *in
avanti* hanno l'epipolo dentro l'immagine, nel punto da cui la scena sembra
espandersi. È il caso di ogni telecamera montata su un'auto.

Poiché i piani immagine sono due, la condizione va verificata su ciascuna
immagine separatamente. Se ad esempio si ruota verso l'interno una sola delle
due fotocamere, lasciando la base laterale di prima, il suo piano immagine
smette di essere parallelo alla base e il suo epipolo torna a distanza finita,
mentre l'altro resta all'infinito.

Con fotocamere calibrate e in coordinate normalizzate, il vincolo si scrive per
mezzo della **matrice essenziale**
$\mathbf{E} = [\mathbf{t}]_\times \mathbf{R}$, introdotta da Longuet-Higgins su
*Nature* nel 1981 insieme all'algoritmo a otto punti che la stima
{cite}`longuethiggins1981computer`:

$$
\tilde{\mathbf{x}}_R^\top \, \mathbf{E} \, \tilde{\mathbf{x}}_L = 0 .
$$

Qui $\tilde{\mathbf{x}}_L$ e $\tilde{\mathbf{x}}_R$ sono i punti corrispondenti
nelle due immagini, espressi in coordinate omogenee normalizzate (i pixel
moltiplicati per $\mathbf{K}^{-1}$), e la coppia $(\mathbf{R}, \mathbf{t})$
trasforma le coordinate della prima fotocamera in quelle della seconda, secondo
$\mathbf{p}_R = \mathbf{R}\,\mathbf{p}_L + \mathbf{t}$. È la convenzione del
modello stenopeico quando la prima fotocamera sta nell'origine del sistema di
riferimento del mondo. Infine $[\mathbf{t}]_\times$ è la matrice antisimmetrica
associata al prodotto vettoriale per $\mathbf{t}$.

Con fotocamere non calibrate, e con le coordinate in pixel, lo stesso vincolo
si esprime per mezzo della **matrice fondamentale** $\mathbf{F} =
\mathbf{K}_R^{-\top}\, [\mathbf{t}]_\times \mathbf{R}\, \mathbf{K}_L^{-1}$, e

$$
\tilde{\mathbf{x}}_R^\top \, \mathbf{F} \, \tilde{\mathbf{x}}_L = 0 ,
$$

dove $\mathbf{K}_L$ e $\mathbf{K}_R$ sono le matrici degli intrinseci delle due
fotocamere. Il prodotto $\mathbf{F}\tilde{\mathbf{x}}_L$ è la
retta epipolare nella seconda immagine, scritta come terna $(a,b,c)$ dei
coefficienti dell'equazione $au + bv + c = 0$, e il vincolo afferma
semplicemente che $\tilde{\mathbf{x}}_R$ appartiene a quella retta. La matrice
$\mathbf{F}$ ha rango 2, sette gradi di libertà ed è definita a meno di un
fattore di scala {cite}`hartley2004multiple`.

Con otto o più corrispondenze la matrice fondamentale si stima risolvendo un
sistema lineare. Ogni coppia di punti corrispondenti fornisce infatti
un'equazione lineare nei nove elementi di $\mathbf{F}$, e impilando le equazioni
si ottiene il sistema $\mathbf{A}\mathbf{f} = \mathbf{0}$. La soluzione ai
minimi quadrati con $\lVert\mathbf{f}\rVert = 1$ è il vettore singolare destro
di $\mathbf{A}$ associato al valore singolare più piccolo, e si ricava con la
SVD della {doc}`sezione su ortogonalità e proiezioni
</Matematica/ortogonalita-proiezioni>`. La matrice ottenuta ha in genere rango
3, e il rango 2 si impone in un secondo momento, azzerandone il valore singolare
più piccolo. Questo procedimento è l'algoritmo a otto punti, che fornisce stime
accurate solo se le coordinate vengono prima normalizzate, cioè centrate e
riscalate {cite}`hartley2004multiple`.

Con fotocamere calibrate, dalla $\mathbf{E}$ si ricavano le pose. Una matrice
essenziale ha due valori singolari uguali e il terzo nullo,
$\mathbf{E} = \mathbf{U}\,\mathrm{diag}(\sigma, \sigma, 0)\,\mathbf{V}^\top$,
con $\sigma = \lVert\mathbf{t}\rVert$, e da questa scomposizione seguono quattro
coppie candidate. La rotazione è
$\mathbf{R} = \mathbf{U}\mathbf{W}\mathbf{V}^\top$ oppure
$\mathbf{U}\mathbf{W}^\top\mathbf{V}^\top$, dove $\mathbf{W}$ è la rotazione di
$90^\circ$ attorno all'asse $z$ e $\mathbf{U}$ e $\mathbf{V}$ sono presi con
determinante $+1$ (cambiando segno a $\mathbf{E}$ se serve), in modo che
$\det\mathbf{R} = +1$. La traslazione è $\mathbf{t} = \pm\mathbf{u}_3$, la terza
colonna di $\mathbf{U}$. Solo una delle soluzioni, quella corretta, colloca i
punti triangolati davanti a entrambe le fotocamere: è il vincolo di
*cheirality*.

Si noti che la traslazione resta nota solo a meno di scala, perché il vincolo è
omogeneo in $\mathbf{E}$: è l'ambiguità di scala della *structure from motion*.
La stima degenera in due casi. Il primo è quello di una scena piana, in cui le
corrispondenze sono legate da un'omografia: la stima lineare a otto punti
degenera, e anche con il minimo di cinque corrispondenze restano due soluzioni.
Il secondo è quello di una fotocamera che ruota senza traslare, perché allora
$\mathbf{t} = \mathbf{0}$ ed $\mathbf{E}$ è nulla {cite}`hartley2004multiple`.

In pratica le due immagini si rettificano, cioè si applica a ciascuna
un'omografia che porta gli epipoli all'infinito. Dopo la rettificazione le rette
epipolari sono orizzontali e allineate fra le due immagini, e [la ricerca della
corrispondenza si riduce a uno scorrimento lungo la stessa riga di
pixel]{.pt-matita}. Per questo le telecamere stereo si montano affiancate e
allineate.

`````

## Dalla disparità alla profondità

Il caso più semplice è quello in cui tutte le rette epipolari sono orizzontali e
la riga numero cento della prima immagine corrisponde alla riga numero cento
della seconda: per trovare il punto corrispondente basta allora scorrere una
riga di pixel. Questa situazione si ottiene in due modi: montando le due
fotocamere affiancate e ben allineate, oppure correggendo le immagini dopo lo
scatto, con un calcolo che le deforma quanto basta a portarle in quella
posizione.

In tutti e due i casi si dice che le immagini sono **rettificate**. Per immagini
rettificate la geometria si riduce a una relazione sola: la profondità di un
punto è inversamente proporzionale al suo spostamento fra un'immagine e l'altra.
In formula, $Z = fB/d$, dove $Z$ è la profondità, $f$ la focale, $B$ la distanza
fra le due fotocamere e $d$ lo spostamento del punto. È anche il principio della
visione con due occhi, e in generale della visione **stereo**, quella che usa
due fotocamere.

`````{tab} Elementare

Tieni un dito davanti al naso e chiudi prima un occhio e poi l'altro: il dito
salta. Ora allontanalo il più possibile: salta molto meno. Quel salto si chiama
**disparità**, e misurarlo vuol dire misurare la distanza. Se il dito è vicino
il salto è grande, se è lontano il salto è piccolo, e un oggetto infinitamente
lontano non salta affatto.

[La relazione è inversa, non diretta: se la distanza raddoppia, il salto si
dimezza]{.pt-matita}. Prendi una telecamera con trenta centimetri fra i due
obiettivi e una focale di $700$ pixel: un oggetto largo un metro, posto a un
metro, ne occupa $700$. Un oggetto a un metro salta di $700 \times 0{,}30 = 210$
pixel, uno a due metri di $105$, uno a quattro metri di $52{,}5$ e uno a otto
metri di poco più di $26$. I valori dipendono dalla focale e dalla distanza fra
gli obiettivi; il dimezzamento a ogni raddoppio della distanza, invece, vale
sempre.

Questa relazione ha due conseguenze concrete. La prima è che la visione stereo è
precisa da vicino e imprecisa da lontano: con quella telecamera, un errore di
mezzo pixel nella misura del salto vale un centimetro a due metri di distanza e
sei metri a cinquanta. A due metri il salto è di centocinque pixel, e mezzo
pixel ne è una frazione minima; a cinquanta metri è di poco più di quattro
pixel, e mezzo pixel ne è quasi un ottavo. Un ottavo di cinquanta metri fa
circa sei metri.

La seconda conseguenza riguarda le due grandezze su cui si può agire.
Allontanare fra loro le telecamere ingrandisce i salti, e quindi aumenta la
precisione, ma restringe la zona che entrambe vedono. Lo zoom ha lo stesso
effetto: ingrandisce i salti e insieme riduce la porzione di mondo inquadrata.
Da questo compromesso dipende il modo in cui si costruisce una telecamera
stereo, e lo stesso compromesso vale per i nostri occhi, che distano sei
centimetri l'uno dall'altro.

Il metodo fallisce del tutto davanti a un muro bianco. Se lungo la riga da
esplorare tutti i pixel si somigliano, non c'è modo di stabilire quale
corrisponda a quale. La geometria ha ridotto la ricerca a una retta, ma su
quella retta serve comunque qualcosa da riconoscere.

Per ottenere la distanza di ogni singolo pixel si aggiunge allora qualcosa che
la geometria non contiene: l'ipotesi che le superfici siano per lo più lisce,
cioè che due pixel vicini stiano quasi sempre più o meno alla stessa distanza.
In questo modo le distanze del muro bianco si ricavano estendendo verso
l'interno quelle misurate sui suoi bordi, dove qualcosa da riconoscere c'era.

Di solito l'ipotesi funziona, ma a volte produce errori: davanti a una vetrata,
o al bordo di un tavolo che si affaccia sul vuoto, trasforma in una rampa dolce
un salto di distanza che nella realtà è netto.

`````

`````{tab} Superiore

Consideriamo due fotocamere identiche, con assi ottici paralleli e base $B$ (la
distanza fra i centri ottici). Un punto a profondità $Z$ si proietta nelle due
immagini nelle posizioni

$$
u_L = f\frac{X}{Z} + c_x, \qquad u_R = f\frac{X - B}{Z} + c_x ,
$$

da cui la disparità $d = u_L - u_R = fB/Z$ e quindi

$$
Z = \frac{f B}{d}.
$$

Le conseguenze si ricavano derivando:
$\partial Z / \partial d = -fB/d^2 = -Z^2/(fB)$. Per un errore di disparità
$\delta d$, l'errore in profondità è $\delta Z \approx Z^2\,\delta d/(fB)$, che
cresce con il quadrato della profondità e si riduce allargando la base o
allungando la focale. Ad esempio, con $f = 700$ pixel e $B = 0{,}30$ m, cioè
$fB = 210$, un errore di mezzo pixel vale $4 \cdot 0{,}5/210 \approx 0{,}01$ m a
$2$ m e $2500 \cdot 0{,}5/210 \approx 6$ m a $50$ m.

[Per questo motivo la disparità, che è proporzionale a $1/Z$, è spesso una
parametrizzazione numericamente migliore della profondità stessa]{.pt-matita}:
campionarla in modo uniforme significa campionare finemente il vicino e
grossolanamente il lontano, e concentrare così i campioni dove serve precisione.

Il calcolo denso della disparità è un problema di ottimizzazione, e la sua
tassonomia classica {cite}`scharstein2002taxonomy` ne distingue quattro
componenti: una misura di somiglianza fra finestre (differenze assolute,
correlazione normalizzata, *census transform*), un'aggregazione spaziale, il
calcolo della disparità, che sceglie per ogni pixel quella di costo minimo o,
nei metodi globali, minimizza un'energia con un termine di regolarità che
favorisce disparità localmente costanti, e un raffinamento sub-pixel.

Nel raffinamento rientra di solito anche il controllo incrociato (*left-right
check*): la disparità si calcola due volte, prendendo come riferimento prima
l'immagine sinistra e poi la destra, e si scartano i pixel su cui le due stime
non concordano. Vengono scartate soprattutto le occlusioni: un punto visto da
una sola fotocamera non ha un punto corrispondente nell'altra immagine. Il
termine di regolarità, invece, colma i vuoti nelle zone prive di tessitura
applicando un prior sulla forma delle superfici, che non fa parte della
geometria. Le reti moderne lo sostituiscono con un prior appreso da grandi
collezioni di scene.

`````

## Quando di mezzo c'è il tempo: il flusso ottico

La visione stereo confronta due immagini riprese nello stesso istante da
posizioni diverse. Il **flusso ottico** (*optical flow*) confronta invece due
immagini riprese in istanti diversi, e stima per ogni pixel di quanto si è
spostato. Ciò che misura è il moto relativo, senza distinguere se a muoversi sia
la scena o la fotocamera: che tutta la scena rigida scorra verso sinistra o che
la telecamera si sposti verso destra, la ripresa è la stessa.

Si tratta dello stesso problema di corrispondenza di prima, ma qui, in generale,
il vincolo epipolare non c'è. Nella visione stereo la retta su cui cercare si
poteva calcolare perché la posizione delle due fotocamere era nota; ora invece
non sappiamo di quanto si è mossa la fotocamera, e per di più la scena può
cambiare forma da sola, come una bandiera, un viso o l'acqua.

Quando però la scena è rigida, cioè si muove tutta insieme, e il movimento della
fotocamera è noto, la retta epipolare ricompare, e permette di ricavare la
profondità da un video girato camminando.

`````{tab} Elementare

Guarda un palo dal finestrino di un treno che parte: scorre in fretta. Guarda
una montagna all'orizzonte: sta quasi ferma. Anche il movimento, come il salto
fra i due occhi, dice qualcosa sulla distanza, e questo effetto si chiama
**parallasse**. È così che, muovendo la testa, stimiamo la profondità di una
scena con un occhio solo.

Per misurare quello scorrimento bisogna ritrovare, nel fotogramma successivo, il
pezzo di scena che nel primo aveva un certo colore. Il metodo si basa su
un'ipotesi: che lo stesso pezzo di scena abbia lo stesso colore da un fotogramma
al successivo. Di solito il mondo la rispetta; quando non la rispetta, il metodo
fallisce. Se per esempio una nuvola copre il sole, la piazza si scurisce tutta
insieme: non si è mosso niente, eppure il calcolo vede movimento dappertutto.
L'ombra di una persona che scivola su un muro fermo produce lo stesso effetto.

C'è poi un limite curioso, che si chiama **problema dell'apertura** (*aperture
problem*). Punta un tubo di cartone stretto verso un palo che si muove: dentro
il tubo si vede solo un tratto di bordo che scivola, e da lì non si può dire se
il palo si sposta di lato o anche in diagonale, perché il movimento del bordo
lungo sé stesso non produce alcun cambiamento visibile. Per vedere anche quel
movimento serve uno spigolo, oppure bisogna mettere insieme l'indizio che danno
le zone vicine.

`````

`````{tab} Superiore

L'ipotesi di partenza è la **costanza della luminosità** (*brightness
constancy*): lo stesso punto della scena ha lo stesso valore in due fotogrammi
consecutivi, $I(x, y, t) = I(x + \delta x,\, y + \delta y,\, t + \delta t)$.
Sviluppando il secondo membro al primo ordine si ottiene l'equazione del flusso
ottico

$$
I_x \dot{x} + I_y \dot{y} + I_t = 0,
$$

dove $(\dot{x}, \dot{y})$ è il flusso incognito, cioè la velocità con cui
l'immagine del punto scorre sul sensore, e $I_x, I_y, I_t$ sono le derivate
parziali dell'immagine rispetto alle due direzioni e al tempo. Per ogni pixel si
ha un'equazione in due incognite, e questa è la forma algebrica del **problema
dell'apertura**: del flusso è determinata solo la componente parallela al
gradiente.

Le due soluzioni storiche, entrambe del 1981, rendono il sistema determinato in
modi diversi. **Lucas e Kanade** assumono che il flusso sia costante in una
finestra, e risolvono ai minimi quadrati il sistema sovradeterminato che ne
risulta: la matrice da invertire è la stessa $\mathbf{M}$ di Harris, e il flusso
è ben determinato solo dove c'è un angolo {cite}`lucas1981iterative`. **Horn e
Schunck** aggiungono invece un termine globale di regolarità che penalizza le
variazioni del flusso, e ottengono così una stima densa
{cite}`horn1981determining`. La struttura, un termine di dato locale più un
prior di regolarità, è la stessa della stereo densa.

Anche i metodi appresi conservano questa struttura. **RAFT** costruisce
esplicitamente il volume di correlazione fra tutte le coppie di pixel (il
"dato"), e poi lo interroga con un aggiornamento ricorrente che raffina il campo
di flusso un passo alla volta (il "prior") {cite}`teed2020raft`.

`````

Riassumendo, nel problema dell'apertura chi guarda un tratto di bordo misura
soltanto la componente del movimento che attraversa il bordo, mentre la
componente che scivola lungo il bordo resta invisibile. La
{numref}`fig-apertura-flusso` mostra il fenomeno in movimento: il palo si
sposta, e la finestrella di sinistra non riesce a stabilire di quanto.

```{figure} ../figures/apertura-flusso.svg
:name: fig-apertura-flusso
:alt: "Due finestrelle rotonde affiancate, e in ciascuna scorre lo stesso palo inclinato che si muove verso destra. A sinistra si vede solo un tratto di bordo, e la freccia di ciò che si misura punta in diagonale, più corta della freccia del movimento vero, che è orizzontale. A destra si vede la punta del palo, e la freccia del misurato coincide con quella del movimento vero."
:width: 94%

Lo stesso palo e lo stesso identico movimento, guardati da due finestrelle
diverse. A sinistra si vede solo un tratto di bordo, e di quel movimento si
recupera la sola componente perpendicolare al bordo. A destra la finestrella
contiene la punta, e non manca più niente.
```

I due numeri sotto le finestrelle si ricavano dalla geometria del disegno: non
sono valori scelti per illustrare. Il palo si sposta di 96 pixel in
orizzontale; la finestrella di sinistra, che vede solo un tratto di bordo, ne
misura 85, e per di più in una direzione sbagliata, obliqua invece che
orizzontale.

Sembra un errore di undici pixel su novantasei, poco più del dieci per cento, ma
quegli undici pixel non sono l'errore. La freccia misurata e la freccia che
manca per arrivare al movimento vero sono perpendicolari fra loro, e due frecce
perpendicolari non si sommano come si sommano i numeri: si compongono come i
cateti di un triangolo rettangolo, secondo il teorema di Pitagora.

La freccia che manca è lunga 45 pixel, e infatti
$\sqrt{85^2 + 45^2} = \sqrt{9250} = 96{,}2$, cioè i novantasei pixel di partenza
a meno degli arrotondamenti. In definitiva [si perde quasi la metà del
movimento, non un decimo]{.pt-matita}, e la perdita sfugge perché avviene in una
direzione diversa da quella in cui si misura.

Quei 45 pixel sono scivolati lungo il bordo, e in quella direzione il movimento
del palo non cambia niente di ciò che si vede. Dentro la finestrella non hanno
lasciato traccia, e quindi nessuna osservazione, per quanto attenta, li può
recuperare. Per questo, nel metodo di Lucas e Kanade, che stima il flusso
supponendolo costante in una piccola finestra, la finestra va messa dove c'è uno
spigolo. Il motivo non è che lì l'immagine sia più nitida: uno spigolo ha due
bordi in due direzioni diverse, e il movimento che scivola lungo il primo si
vede attraversare il secondo.

`````{tab} Elementare

Da dove vengono l’85 e il 45, se il movimento è di 96? Dall'inclinazione del
palo, che nel disegno è di 62 gradi. Il movimento è il lato più lungo di un
triangolo rettangolo, e le sue due parti, quella di traverso al palo e quella
lungo il palo, sono gli altri due lati. In un triangolo rettangolo con un angolo
di 62 gradi, il lato opposto a quell'angolo è sempre $0{,}883$ volte il lato più
lungo, e il lato adiacente $0{,}469$ volte. Sono due numeri fissi per
quell'angolo, e una calcolatrice li fornisce con i tasti «sin» e «cos».

La parte che si misura è quindi $96 \times 0{,}883$, quasi $85$; la parte che si
perde è $96 \times 0{,}469$, poco più di $45$. Con un palo verticale i due
fattori sarebbero $1$ e $0$, e il movimento orizzontale si misurerebbe per
intero; con un palo orizzontale sarebbero $0$ e $1$, e non se ne misurerebbe
niente.

`````

`````{tab} Superiore

I due fattori di proiezione sono $\sin 62^\circ = 0{,}883$ e
$\cos 62^\circ = 0{,}469$; la componente normale al bordo vale
$96 \sin 62^\circ = 84{,}8$ pixel e quella tangenziale
$96 \cos 62^\circ = 45{,}1$. Solo la prima è determinata dall'equazione del
flusso, perché è la proiezione del moto sul gradiente dell'immagine, e il
gradiente è per costruzione ortogonale al bordo. La seconda appartiene al nucleo
dell'equazione, la direzione su cui il vincolo non dice nulla.

`````

## Molte viste: structure from motion e SLAM

Con due immagini e con le fotocamere calibrate si ricava la forma della scena,
ma non le sue dimensioni. Nella visione stereo la distanza fra le due fotocamere
era nota, e da quella si ricavavano le distanze in metri. Se invece una persona
ha scattato le due foto camminando, nessuno sa di quanto si sia spostata, e un
palazzo fotografato da lontano e un plastico fotografato da vicino producono le
stesse due immagini.

Per risolvere questa ambiguità serve un'informazione che viene da fuori: un
oggetto di misura nota inquadrato nella scena, oppure una **centralina
inerziale** (*inertial measurement unit*), il sensore del telefono che rileva
spostamenti e rotazioni. Sommando istante per istante le accelerazioni che
misura, la centralina inerziale ricava la velocità, e sommando a sua volta la
velocità ricava di quanti centimetri ci si è mossi.

Con molte immagini si può fare di più. Il problema di stimare insieme *dove
erano le fotocamere* e *dov'erano i punti*, avendo a disposizione le sole foto,
prende il nome di **structure from motion**.

`````{tab} Elementare

È il problema dell'uovo e della gallina. Se sapessi dove sono le fotocamere,
calcolare i punti 3D sarebbe geometria elementare; se sapessi dove sono i punti,
sarebbe altrettanto elementare calcolare le posizioni delle fotocamere. Non
conosci né l'uno né l'altro, e devi trovarli insieme.

Si procede per gradi. Si parte da due foto e si stima una
soluzione approssimata; poi si aggiungono le altre foto una alla volta, e ogni
tanto si aggiusta tutto insieme, minimizzando un unico errore: la distanza fra
la posizione in cui ogni punto appare nelle foto e quella in cui il modello
attuale dice che dovrebbe apparire. Quasi sempre un punto non compare in gran
parte delle foto, e l'aggiustamento usa soltanto quelle in cui c'è. Quando la
distanza è piccola per ogni punto, in ognuna delle foto che lo contengono, la
ricostruzione è coerente.

L'ordine in cui si procede ha una ragione. L'aggiustamento può solo ridurre
l'errore: parte dalla sistemazione che ha e la ritocca, finché qualunque altro
ritocco peggiorerebbe le cose. Partendo da una disposizione a caso, quindi, si
arriva quasi sempre a una sistemazione completamente sbagliata da cui nessun
ritocco fa
uscire, con le fotocamere collocate dove non erano e i punti disposti di
conseguenza, in modo da confermare quelle posizioni. [Le due foto iniziali
servono a partire già abbastanza vicino alla risposta giusta]{.pt-matita}.

Quando lo stesso calcolo si esegue in tempo reale, mentre il dispositivo si
muove, prende il nome di **SLAM**, sigla di *simultaneous localization and
mapping*, cioè «localizzarsi e disegnare la mappa nello stesso momento». È di
nuovo il problema dell'uovo e della gallina, con in più la necessità di
risolverlo in fretta. Lo eseguono un robot aspirapolvere, un visore per la
realtà aumentata e un drone che rientra da solo.

`````

`````{tab} Superiore

Il criterio da minimizzare è l’**errore di riproiezione** (*reprojection
error*). Date le posizioni $\mathbf{u}_{ij}$ in cui i punti sono stati
osservati, le incognite sono i parametri delle fotocamere
$\{\mathbf{K}_j, \mathbf{R}_j, \mathbf{t}_j\}$ e i punti $\{\mathbf{p}_i\}$:

$$
\min_{\{\mathbf{K}_j,\, \mathbf{R}_j,\, \mathbf{t}_j\},\; \{\mathbf{p}_i\}}
\; \sum_{i,j} m_{ij} \,\big\| \, \mathbf{u}_{ij} - \pi(\mathbf{K}_j,
\mathbf{R}_j, \mathbf{t}_j, \mathbf{p}_i) \, \big\|^2 ,
$$

dove $\pi$ è la proiezione, $\mathbf{u}_{ij}$ è la posizione in cui il punto $i$
è stato *osservato* nell'immagine $j$, e $m_{ij}$ vale 1 se quell'osservazione
esiste e 0 altrimenti. Questa minimizzazione congiunta si chiama **bundle
adjustment**, e si risolve con il metodo di Levenberg-Marquardt sfruttando la
struttura sparsa del problema.

Ogni residuo dipende da un solo punto e da una sola fotocamera, quindi nella
matrice delle equazioni normali il blocco dei punti è diagonale a blocchi
$3 \times 3$, e si elimina con il complemento di Schur {cite}`triggs2000bundle`.
Resta un sistema ridotto nelle sole fotocamere, di dimensione proporzionale al
loro numero, che con un solutore denso ha a ogni iterazione un costo cubico in
quel numero. Poiché ogni punto compare in poche immagini, inoltre, è sparso
anche il blocco che lega punti e fotocamere.

[Il problema non è convesso, e richiede una buona inizializzazione]{.pt-matita};
per questo le pipeline procedono in modo incrementale invece di ottimizzare
tutto fin dall'inizio {cite}`schoenberger2016structure`. La soluzione è definita
a meno di una similarità, che ha sette gradi di libertà (rotazione, traslazione
e scala), e senza un'informazione esterna la scala globale resta indeterminata.

Il risultato «a meno di una similarità», però, vale solo con gli intrinseci
noti. Senza calibrazione l'ambiguità è molto più ampia: si ottiene una
ricostruzione *proiettiva*, che non conserva né gli angoli né i rapporti fra
lunghezze, ed equivale a vedere il palazzo attraverso una deformazione
prospettica arbitraria. Per riportarla a una forma metrica bisogna allora
stimare gli intrinseci a posteriori, con l’**auto-calibrazione**, e questa è
un'altra ragione per calibrare prima.

`````

La geometria a più viste sembra la parte più tecnica, ma ha un uso immediato.
Una ricostruzione *structure from motion* calcola, insieme ai punti, le **pose**
delle fotocamere, cioè la posizione e la direzione di vista di ciascuna. Queste
pose sono l'ingresso dei metodi della {doc}`sezione sul rendering neurale
<rendering-neurale>`, che ricostruiscono una scena a partire dalle sue
fotografie. Quei metodi, però, non verificano le pose che ricevono: se sono
sbagliate, la ricostruzione è confusa, e il difetto non sta nella rete.

## Profondità da una sola immagine

Da un'immagine sola la profondità è matematicamente indeterminata, perché è
andata perduta nello scatto e nessun calcolo la può ricostruire. Eppure noi la
percepiamo anche guardando una fotografia con un occhio solo, e da qualche anno
la stimano anche le reti. La contraddizione è solo apparente, e la sua
spiegazione mostra fin dove arriva la geometria.

`````{tab} Elementare

Guardando la foto di una strada sai benissimo che le case in fondo sono lontane,
e non lo sai per geometria, ma perché conosci il mondo. Sai quanto è grande una
porta; sai che le righe della carreggiata sono parallele, e quindi che se
convergono è per effetto della prospettiva; sai che il cielo è dietro, che un
oggetto che ne copre un altro sta davanti, e che la foschia rende più chiari gli
oggetti lontani.

Una rete addestrata su milioni di foto, ciascuna con la sua profondità misurata,
impara la stessa cosa: non calcola la distanza, la riconosce, perché ha visto
abbastanza scene da sapere come si dispongono di solito. È una capacità
preziosa, ma ha un limite preciso: [poiché è un ricordo statistico e non una
misura, si può ingannare]{.pt-matita}. Una fotografia di una fotografia, ad
esempio, viene interpretata come una scena vera, e un plastico ben fatto come un
palazzo.

C'è poi un limite che viene dalla geometria: la foto, da sola, non dà la scala.
Una rete addestrata a ordinare la scena dal vicino al lontano dice senza esitare
che l'auto sta più indietro dell'albero, ma non se i due siano a dieci metri o a
cento, né quante volte l'auto sia più lontana dell'albero. Questa informazione
può venire soltanto dalla conoscenza del mondo, come le dimensioni di una porta
o di un'auto, e allora la risposta è affidabile quanto quel ricordo. Davanti a
un plastico ben fatto, ad esempio, la rete sbaglia di tante volte quante il
plastico è più piccolo del vero.

Per lo stesso motivo, durante l'addestramento la rete non viene valutata sulle
distanze assolute: prima si riportano la sua risposta e la distanza vera alla
stessa unità di misura, e solo dopo le si confronta.

`````

`````{tab} Superiore

Il problema è mal posto in senso stretto, perché infinite scene generano la
stessa immagine, e la classe di ambiguità comprende almeno la scala globale. Un
modello monoculare, quindi, non risolve la geometria: stima soltanto una
statistica della distribuzione della profondità data l'immagine, quella che la
loss premia (la media con l'errore quadratico, la mediana con l'errore
assoluto).

Ne segue la distinzione fra la **profondità relativa** (l'ordinamento, oppure
l'inversa della profondità a meno di scala e offset, che è ciò che predice
MiDaS) e la **profondità metrica**, espressa in metri. Dalla profondità relativa
non si ricavano nemmeno i rapporti fra le distanze, perché uno spostamento
costante della disparità non equivale a uno spostamento costante della
profondità. La profondità metrica richiede che il prior contenga anche le
dimensioni degli oggetti e che la focale sia nota o stimata, perché la stessa
scena ripresa con un grandangolo o con un teleobiettivo suggerisce distanze
diverse. Con più viste, invece, bastano la base nota o un sensore inerziale.

La loss, di conseguenza, deve ignorare le grandezze che l'immagine non
determina. Eigen e colleghi (2014), ad esempio, usano un errore logaritmico
invariante alla scala: posto $e_i = \log \hat{y}_i - \log y_i^*$ sugli $n$ pixel
validi,

$$
\mathcal{L} = \frac{1}{n}\sum_i e_i^2 - \frac{\lambda}{n^2}\Big(\sum_i e_i\Big)^2 .
$$

Per $\lambda = 1$ la loss è la varianza degli $e_i$, e non cambia se si
moltiplica la profondità predetta per una costante, perché il logaritmo della
costante si somma a ogni $e_i$ e la varianza non ne risente. Con
$\lambda = 0{,}5$, il valore usato nell'addestramento, la loss conserva invece
un po’ di informazione sulla scala assoluta.

Per la profondità relativa si aggiunge l'invarianza all'offset. Prima del
confronto, la predizione $\mathbf{d}$ si allinea al bersaglio $\mathbf{d}^*$ con
la scala $s$ e lo scarto $t$ che minimizzano $\sum_i (s\,d_i + t - d^*_i)^2$, e
la loss misura l'errore che resta dopo l'allineamento.

Il progresso decisivo è venuto soprattutto dai dati. **MiDaS** mostra che,
mescolando dataset molto diversi (un sensore di profondità per interni,
fotografie e video stereo dal web, film girati in 3D, ricostruzioni *structure
from motion*), ciascuno con la propria nozione di
profondità e la propria scala, si ottiene un modello che generalizza a scene mai
viste. A renderlo possibile è una loss invariante a scala e offset, che permette
di sommare gradienti provenienti da sorgenti non commensurabili
{cite}`ranftl2022towards`. **Depth Anything** estende la stessa strategia ai
dati non etichettati, usando un modello maestro (*teacher*) per assegnare
pseudo-etichette a milioni di immagini {cite}`yang2024depth`.

In definitiva, [la geometria fornisce vincoli esatti ma insufficienti,
l'apprendimento fornisce un prior sufficiente ma fallibile, e i sistemi che
funzionano li usano entrambi]{.pt-matita}. Un metodo stereo appreso, per
esempio, mantiene la ricerca lungo la retta epipolare e impara solo la parte
ambigua del problema; una pipeline di ricostruzione usa la profondità monoculare
per l'inizializzazione e la geometria a più viste per correggerla.

Alcuni metodi spostano il confine ancora più in là: sono reti addestrate su
moltissime scene che, da una coppia di fotografie non calibrate, stimano
direttamente mappe di punti 3D, da cui si ricavano poi la focale e le pose
{cite}`wang2024dust3r`. In questo caso un prior appreso prende il posto della
catena di corrispondenze, consenso e bundle adjustment.

`````

## In pratica: la geometria si può verificare

Le due affermazioni centrali della geometria si possono verificare con un
calcolo, senza addestrare niente. Costruiamo una scena artificiale di cui
conosciamo le risposte, e proiettiamola in due fotocamere.

La prima affermazione riguarda la disparità: misurando di quanto un punto si
sposta fra la prima e la seconda immagine, si può risalire alla sua distanza. La
seconda riguarda la retta epipolare: un punto che nella prima immagine occupa
una certa posizione, nella seconda deve cadere su una retta precisa, calcolabile
in anticipo. Se le due affermazioni sono vere, il calcolo deve restituire
esattamente i numeri da cui siamo partiti.

```python
import numpy as np

# --- una fotocamera: matrice degli intrinseci ---
f, cx, cy = 700.0, 320.0, 240.0          # focale e centro, in pixel
K = np.array([[f, 0, cx],
              [0, f, cy],
              [0, 0,  1]])

def proietta(K, R, t, P):
    """Porta i punti 3D P (N,3) nel sistema della fotocamera e li proietta."""
    Pc = P @ R.T + t                      # rototraslazione nel sistema camera
    x = Pc @ K.T                          # proiezione prospettica (omogenea)
    return x[:, :2] / x[:, 2:3]           # la divisione per Z: qui si perde la profondità

rng = np.random.default_rng(0)
P = np.column_stack([rng.uniform(-1.5, 1.5, 8),
                     rng.uniform(-1.0, 1.0, 8),
                     rng.uniform( 4.0, 9.0, 8)])   # otto punti davanti alle camere

# --- caso rettificato: seconda camera traslata di B lungo x, stessa orientazione ---
B = 0.30                                   # base, in metri
R1, t1 = np.eye(3), np.zeros(3)
R2, t2 = np.eye(3), np.array([-B, 0.0, 0.0])

u1 = proietta(K, R1, t1, P)
u2 = proietta(K, R2, t2, P)

disparita = u1[:, 0] - u2[:, 0]
Z_stimata = f * B / disparita

print("profondità vera   :", [round(float(z), 3) for z in P[:, 2]])
print("profondità stimata:", [round(float(z), 3) for z in Z_stimata])
print("errore massimo sotto 1e-12:", np.abs(Z_stimata - P[:, 2]).max() < 1e-12)
print("righe uguali (rettificato):", np.allclose(u1[:, 1], u2[:, 1]))
```

```text
profondità vera   : [8.316, 6.707, 5.499, 6.113, 4.142, 4.621, 7.353, 7.236]
profondità stimata: [8.316, 6.707, 5.499, 6.113, 4.142, 4.621, 7.353, 7.236]
errore massimo sotto 1e-12: True
righe uguali (rettificato): True
```

Le due file di numeri coincidono, e l'errore massimo sta sotto $10^{-12}$ metri:
è zero, a meno degli arrotondamenti che il computer introduce quando rappresenta
un numero con la virgola. La profondità si ottiene moltiplicando la focale
(quanto la fotocamera ingrandisce, qui $700$) per la base (la distanza fra le
due fotocamere, qui $30$ centimetri) e dividendo per la disparità misurata,
secondo la relazione $Z = fB/d$, che è un'identità.

La riga `righe uguali` conferma la seconda affermazione: con le due fotocamere
affiancate e allineate, il pixel corrispondente sta sulla stessa riga dell'altra
immagine, e per trovarlo basta scorrere quella riga.

Consideriamo ora il caso generale, con la seconda fotocamera ruotata di otto
gradi attorno alla verticale, come due telecamere puntate leggermente l'una
verso l'altra. Qui non esiste più una riga su cui cercare, ma la retta
epipolare esiste ancora. Il programma raccoglie la posizione reciproca delle
due fotocamere, insieme ai loro parametri intrinseci, nella matrice
fondamentale (nel codice `F`), che ha tre righe e tre colonne: moltiplicata per
un pixel della prima immagine, fornisce i tre coefficienti $a$, $b$, $c$ della
retta $au + bv + c = 0$ su cui cercare il pixel corrispondente nella seconda.

Il programma verifica poi, punto per punto, se il pixel della seconda immagine
cade sulla retta o fuori. Il residuo misura di quanto ne cade fuori: è lo
stesso termine che nella {doc}`sezione su ortogonalità e proiezioni
</Matematica/ortogonalita-proiezioni>` indica lo scarto fra un punto e la sua
ombra, cioè la parte che il modello non spiega. Il residuo vale zero quando il
pixel sta sulla retta; il suo valore, però, non è espresso in pixel, e va
convertito.

```python
ang = np.deg2rad(8.0)
Ry = np.array([[ np.cos(ang), 0, np.sin(ang)],   # rotazione attorno all'asse y
               [ 0,           1, 0          ],   # (la verticale): la seconda riga
               [-np.sin(ang), 0, np.cos(ang)]])  # e colonna restano identiche
t3 = np.array([-B, 0.02, 0.0])
u3 = proietta(K, Ry, t3, P)

def antisimmetrica(v):
    """La matrice che realizza il prodotto vettoriale: [v]_x @ w == np.cross(v, w)."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])

F = np.linalg.inv(K).T @ antisimmetrica(t3) @ Ry @ np.linalg.inv(K)

def omogenee(u):
    return np.column_stack([u, np.ones(len(u))])

residuo = np.einsum('ij,jk,ik->i', omogenee(u3), F, omogenee(u1))
rette = omogenee(u1) @ F.T                  # la retta di ogni punto: (a, b, c)
norma = np.hypot(rette[:, 0], rette[:, 1])  # la lunghezza di (a, b)
print("residuo massimo sotto 1e-12:", np.abs(residuo).max() < 1e-12)
print("sqrt(a^2+b^2), min e max   :",
      f"{norma.min():.1e}", f"{norma.max():.1e}")
rapporti = np.linalg.norm(rette, axis=1) / norma
print("tutti e tre contro (a, b)  :", [round(float(r)) for r in rapporti])
print("distanza in pixel sotto 1e-9:", (np.abs(residuo) / norma).max() < 1e-9)
print("residuo 0,3 in pixel       :", round(0.3 / norma.mean()))
```

```text
residuo massimo sotto 1e-12: True
sqrt(a^2+b^2), min e max   : 4.1e-04 4.4e-04
tutti e tre contro (a, b)  : [277, 353, 334, 145, 404, 133, 314, 208]
distanza in pixel sotto 1e-9: True
residuo 0,3 in pixel       : 706
```

Il residuo resta sotto $10^{-12}$, cioè è ancora una volta zero. Per esprimerlo
in pixel bisogna dividerlo per la lunghezza dei primi due coefficienti della
retta, $\sqrt{a^2+b^2}$, che qui sta fra $4{,}1 \cdot 10^{-4}$ e
$4{,}4 \cdot 10^{-4}$. È questa divisione a trasformare un numero algebrico in
una distanza. Dividendo invece per la lunghezza di tutti e tre i coefficienti si
otterrebbe, secondo il punto, un numero da centotrenta a quattrocento volte più
piccolo e privo di significato.

Come termine di paragone, un residuo di $0{,}3$ corrisponderebbe a settecento
pixel di scostamento, più dell'intera larghezza dell'immagine, che nel programma
è di seicentoquaranta pixel (il centro sta a $320$). Il residuo trovato, diviso
per la lunghezza dei primi due coefficienti, sta invece sotto un miliardesimo di
pixel: per ognuno degli otto punti il pixel nella seconda immagine sta sulla
retta calcolata a partire dalla prima.

In questa verifica non intervengono né reti né dati: il risultato è un'identità
algebrica che dipende solo da come è fatta la proiezione, e per questo motivo la
geometria della visione artificiale non è invecchiata.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Scattando una foto si perde la distanza. Un pixel dice in quale direzione
  guardare, ma non quanto lontano: la mano vicina e la Torre di Pisa lontana, se
  sono allineate con l'obiettivo, finiscono nello stesso punto della foto.
  Nell'immagine la distanza non c'è più, e va ricostruita con informazioni che
  vengono da fuori.
- Prima di qualunque calcolo bisogna misurare la fotocamera (quanto ingrandisce,
  dove l'asse dell'obiettivo incontra il sensore, quanto l'obiettivo incurva le
  rette): è la
  calibrazione, e si fa fotografando una scacchiera. Senza queste misure i pixel
  non si traducono in direzioni, e nessuna risposta può essere in metri; per i
  metri, poi, serve in più una lunghezza nota.
- Con due foto il punto corrispondente non si cerca in tutta l'immagine, ma
  lungo una retta che si calcola in anticipo dalla posizione reciproca delle
  due fotocamere calibrate, la retta epipolare. Se le fotocamere sono montate
  affiancate e allineate, quella retta è la stessa riga di pixel nelle due
  immagini.
- La distanza si ricava dal salto di un punto fra le due immagini, con una
  relazione inversa: se la distanza raddoppia, il salto si dimezza. Per questo
  la visione a due occhi è precisa da vicino e imprecisa da lontano, e
  allontanare le telecamere aumenta la precisione ma restringe la zona che
  entrambe vedono.
- Lo stesso ragionamento vale nel tempo invece che nello spazio, come quando si
  guarda un palo dal finestrino di un treno, ma con dei limiti: un cambio di
  luce fa vedere movimento dove non c'è, su una superficie senza disegni non c'è
  niente da riconoscere, e guardando solo un pezzo di bordo non si vede il
  movimento lungo il bordo stesso.
- Con molte foto si stimano insieme le posizioni delle fotocamere e quelle dei
  punti, aggiustandole finché ogni punto non cade dove il modello dice che
  dovrebbe cadere. Resta comunque indeterminata la dimensione della scena: dalle
  foto non si capisce se sia un palazzo o un plastico.
- Da una foto sola la distanza è indeterminata per ragioni geometriche, eppure
  le reti la stimano bene: non la calcolano, la riconoscono, perché hanno visto
  milioni di scene. Il risultato è ottimo in pratica, ma la rete si può
  ingannare per costruzione (una fotografia di una fotografia la inganna) e non
  conosce la scala, salvo quella che ricava dalle dimensioni degli oggetti che
  ricorda.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La proiezione perde una dimensione. Un pixel determina una *direzione*, mai
  una posizione: tutti i punti di una semiretta uscente dal centro ottico danno
  lo stesso pixel. La profondità viene cancellata dalla divisione per $Z$.
- La fotocamera è descritta dal modello stenopeico con la matrice degli
  intrinseci $\mathbf{K}$, che si stima con la calibrazione; senza calibrazione
  i pixel non si traducono in direzioni, e la ricostruzione resta proiettiva.
- Il vincolo epipolare riduce la ricerca della corrispondenza da un piano a una
  retta: $\tilde{\mathbf{x}}_R^\top \mathbf{F} \tilde{\mathbf{x}}_L = 0$.
  Rettificando le immagini si mandano gli epipoli all'infinito lungo
  l'orizzontale, e quelle rette diventano orizzontali e si corrispondono riga
  per riga. Dentro RANSAC il numero minimo di corrispondenze è sette per
  $\mathbf{F}$ e cinque per $\mathbf{E}$, non otto. Dalla $\mathbf{E}$ si
  ricavano $\mathbf{R}$ e $\mathbf{t}$, quest'ultima a meno di scala, e delle
  quattro soluzioni vale quella che colloca i punti davanti a entrambe le
  fotocamere.
- Nel caso rettificato vale $Z = fB/d$: la profondità è inversamente
  proporzionale alla disparità, quindi la stereo è precisa da vicino e imprecisa
  da lontano, con un errore che cresce come $Z^2$.
- Il flusso ottico è lo stesso problema di corrispondenza nel tempo, e non
  distingue se a muoversi sia la scena o la fotocamera. La sua equazione ha due
  incognite per pixel (problema dell'apertura), e il sistema si rende
  determinato con un'ipotesi locale (Lucas-Kanade) o globale (Horn-Schunck).
- La structure from motion stima insieme pose e punti minimizzando l'errore di
  riproiezione (*bundle adjustment*). Con intrinseci noti la scala globale resta
  indeterminata; senza calibrazione l'ambiguità è l'intero gruppo proiettivo. Le
  pose così stimate sono l'ingresso dei metodi di rendering neurale che
  ottimizzano una scena alla volta.
- La profondità da una sola immagine è matematicamente indeterminata: le reti
  non la calcolano, ma applicano un prior appreso. Il prior funziona molto bene
  in pratica, ma è ingannabile per costruzione e non determina la scala
  assoluta, salvo quella che suggerisce dalle dimensioni note degli oggetti.
```

`````

[^omografia]: Un’**omografia** è la trasformazione proiettiva del piano
    $\tilde{\mathbf{x}}' \simeq \mathbf{H}\,\tilde{\mathbf{x}}$, con
    $\mathbf{H}$ matrice $3\times 3$ invertibile e $\simeq$ l'uguaglianza a
    meno di un fattore di scala. Tolto quel fattore restano otto gradi di
    libertà; ogni corrispondenza ne fissa due, una per coordinata, e quattro
    corrispondenze in posizione generale (tre mai allineate) bastano. Lega due
    immagini in due casi: quando i punti osservati stanno tutti su un piano, e
    quando la fotocamera ruota attorno al proprio centro senza spostarsi, con
    $\mathbf{H} = \mathbf{K}\mathbf{R}\mathbf{K}^{-1}$. Sono i due casi in cui
    la stima della matrice essenziale degenera o resta ambigua, e una
    trasformazione dello stesso tipo è quella con cui si rettificano le
    immagini {cite}`hartley2004multiple`.

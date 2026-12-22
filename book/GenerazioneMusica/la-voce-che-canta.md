---
titolo_ricerca: "Sintesi della voce cantata: Vocaloid, DiffSinger, ACE Studio"
descrizione: "Come si fa cantare una macchina: la partitura che fissa altezza e
  durata, il canto cucito con i campioni di Vocaloid, la sintesi neurale in due
  stadi, la diffusione poco profonda di DiffSinger e che cosa fa ACE Studio."
---
# La voce che canta: dalla partitura al suono

Una cantante arriva all'ultima parola di una canzone, «amore». Sull'ultima
sillaba trova una nota lunga, e tiene la «e» di «re» per più di un secondo. Per
tutta la nota la bocca non cambia forma e la vocale resta la stessa; la voce,
però, non resta ferma, perché l'altezza sale e scende di poco, più volte,
attorno alla nota scritta. Già sulla sillaba precedente, «mo», la cantante
aveva fatto partire la «m» un attimo in anticipo, perché la «o» doveva cadere
esattamente sul battito.

Chi parla non deve decidere niente di tutto questo: pronuncia «amore» con
l'intonazione che gli viene spontanea, e ogni suono dura quanto serve. Chi
canta, invece, ha davanti una partitura, che assegna a ogni sillaba una nota,
cioè un'altezza e una durata. La voce deve rispettare quei due valori e, nello
stesso tempo, continuare a suonare come una voce vera.

Per questo una macchina che canta riceve due fogli: il testo e la partitura.
La {doc}`sintesi vocale </SpeechRecognition/sintesi-vocale>` (il
*text-to-speech*, TTS) parte dal solo testo e lascia al modello il compito di
stabilire il ritmo e la melodia; nella sintesi del canto la melodia e il ritmo
sono dati. Con la melodia e il ritmo, la partitura dà anche la risposta alla
domanda che ogni canzone sintetica deve risolvere, cioè in quale istante cada
ciascuna sillaba: il testo, da solo, non lo dice.

Dalla partitura parte Vocaloid 2, il motore di Yamaha del 2007 con cui è nata
Hatsune Miku, che compone la voce concatenando campioni registrati. Ne
partono anche DiffSinger e VISinger, che svolgono lo stesso compito con una
rete neurale, e infine ACE Studio, un prodotto commerciale di cui si conosce
soltanto quel poco che è pubblico.

## Perché cantare non è parlare

Nel passaggio dal parlato al canto cambiano diverse cose, e ogni sistema di
sintesi del canto è costruito per tenerne conto.

Anzitutto, l'altezza e la durata delle note sono dati del problema. Si leggono
nella partitura, nella quale gli autori di DiffSinger contano anche il testo:
per loro è composta da testo, altezze e durate {cite}`liu2022diffsinger`.
VISinger rappresenta la durata di una nota con un numero di frame e la sua
altezza con un numero MIDI {cite}`zhang2022visinger`. I frame sono i brevi
intervalli, lunghi pochi millesimi di secondo, in cui il suono viene diviso; il
numero MIDI è quello che lo standard dei programmi musicali assegna a ogni
tasto del pianoforte.

In secondo luogo, la frequenza fondamentale $f_0$, quella che l'orecchio
percepisce come altezza, nel canto varia più che nel parlato e presenta
sfumature come il vibrato. Gli autori
di VISinger indicano questa ricchezza di variazioni come una delle ragioni per
cui il canto è più difficile da modellare {cite}`zhang2022visinger`.

Le vocali, poi, si tengono a lungo. Per questo la libreria di Vocaloid contiene
vocali tenute registrate appositamente, che i suoi autori considerano
essenziali nella sintesi del canto {cite}`kenmochi2007vocaloid`.

Conta infine il punto in cui la sillaba cade rispetto alla nota. Vocaloid
dispone i campioni in modo che l'attacco della vocale coincida esattamente con
l'inizio della nota, e quindi la consonante che precede la vocale comincia
prima del battito {cite}`kenmochi2007vocaloid`. Nel complesso, il canto
modifica i fonemi, cioè i singoli suoni della lingua, le loro durate e la
prosodia (il ritmo, gli accenti e l'andamento della voce) in modi molto diversi
da quelli del parlato {cite}`yuan2025yue`.

`````{tab} Elementare
Sull'ultima sillaba, nella partitura, c'è un MI che dura 1,28 secondi. I
programmi musicali numerano le note come i tasti di un pianoforte, bianchi e
neri, uno dopo l'altro: è la numerazione MIDI. A quel MI danno il numero 64,
cinque tasti sotto il 69, che è il la su cui si accordano le orchestre. Il la
compie 440 oscillazioni al secondo, e ogni tasto verso il basso ne toglie poco
meno del 6 per cento, cioè moltiplica il loro numero per 0,944. Scendendo dal
la si ottengono così 440, 415, 392, 370, 349 e, al quinto tasto, circa 330
oscillazioni al secondo: è il MI. Dopo dodici tasti, cioè dopo un'ottava, il
numero di oscillazioni è esattamente la metà.

Quella del MI è l'altezza che la partitura prescrive. Una voce che tenesse
quella frequenza per 1,28 secondi, senza nessuna variazione, suonerebbe
piatta.

La cantante, invece, fa oscillare la voce attorno alla nota. Lo scarto dalla
nota si misura in **cent**, i centesimi della distanza fra due tasti
vicini. La voce sale fino a cinquanta cent sopra la nota e scende fino a
cinquanta sotto, e compie questo movimento cinque volte e mezzo al secondo.
L'ondeggiamento si chiama **vibrato**, e per descriverlo bastano due numeri: la
sua ampiezza e la sua velocità. Sul MI da 330 il vibrato porta la voce fra
circa 320 e 339 oscillazioni al secondo. In 1,28 secondi, a cinque
ondeggiamenti e mezzo al secondo, la voce ne compie sette completi.

La durata, invece, non dipende dalla cantante: la nota dura quanto stabilisce
la partitura, e la vocale della sillaba ne occupa quasi tutto il tempo. Sul
battito deve cadere la vocale, e per questo la consonante che la precede
comincia prima. La «m» di «mo», ad esempio, parte qualche centesimo di secondo
prima della sua nota, e occupa la parte finale della nota precedente.

I cinquanta cent e le cinque oscillazioni e mezzo al secondo sono valori scelti
per l'esempio, e non misure prese su una voce vera.
`````

`````{tab} Superiore
Una nota della partitura è una terna (altezza, inizio, durata) a cui è
associata una sillaba. L'altezza è data dal numero MIDI $m$, un intero, e la
frequenza in hertz che la partitura prescrive è

$$
f_m = 440 \cdot 2^{(m-69)/12},
$$

dove $m = 69$ corrisponde al la a 440 Hz. Ogni incremento unitario di $m$ (un
semitono) moltiplica $f_m$ per $2^{1/12}$, e dodici incrementi
raddoppiano la frequenza. Gli scarti da una nota si misurano in **cent**, che
sono centesimi di semitono: una frequenza $f$ dista $1200 \log_2 (f / f_m)$ cent
dalla nota. La scala dei cent è logaritmica, come quella dei numeri MIDI.

Il vibrato è una modulazione in cent della frequenza fondamentale attorno a
quella della nota. La frequenza fondamentale è la $F_0$ della sintesi vocale,
scritta qui in minuscolo come le altre frequenze, e con il vibrato vale

$$
f_0(\tau) = f_m \cdot 2^{\,A \sin(2\pi f_v \tau)/1200},
$$

dove $f_0(\tau)$ è la frequenza fondamentale all'istante $\tau$, misurato in
secondi dall'inizio della nota (la lettera $t$ è riservata al passo della
diffusione), $A$ è la profondità del vibrato in cent e $f_v$ la sua frequenza
in hertz. L'escursione è simmetrica in cent, fra
$f_m \cdot 2^{-A/1200}$ e $f_m \cdot 2^{A/1200}$, ma soltanto quasi simmetrica
in hertz. Poiché $2^{a} - 1 > 1 - 2^{-a}$ per ogni $a > 0$, uno stesso scarto
in cent corrisponde a più hertz sopra la nota che sotto. La formula assume $A$
e $f_v$ costanti per tutta la durata della nota, che è la parametrizzazione più
semplice; i due valori usati nell'esempio (50 cent e 5,5 Hz) non sono misure.

La durata della nota $j$ è un dato, espresso come numero di frame
$b_j = r\,\delta_j$ (arrotondato), dove $\delta_j$ è la durata in secondi e $r$
la frequenza dei frame. Secondo la regola di Vocaloid, i fonemi della sillaba
si dispongono attorno all'inizio della nota: l'attacco della vocale coincide
con l'inizio della nota, e le consonanti che la precedono prendono i propri
frame dalla parte finale della nota precedente {cite}`kenmochi2007vocaloid`. La
partitura, invece, non dice quanti frame spettino a ciascun fonema.
`````

Per il MI della nota lunga, tenuto per 1,28 s con un vibrato di 50 cent a
5,5 Hz, il calcolo procede con il tempo $\tau$ che avanza di un millisecondo
alla volta.

```python
import numpy as np

def frequenza(m):
    """Frequenza fondamentale (Hz) della nota MIDI m: la nota 69 e' 440 Hz."""
    return 440.0 * 2.0 ** ((m - 69) / 12)

# La nota scritta: il MI sopra il do centrale (numero MIDI 64), tenuta 1,28 s.
m, durata = 64, 1.28
fm = frequenza(m)
print(f"nota MIDI {m}: f_m = {fm:.2f} Hz")

# Dal la (69) al MI (64), un tasto alla volta: ognuno moltiplica per 2^(-1/12).
scala = [round(frequenza(n)) for n in range(69, m - 1, -1)]
print(f"dal la al MI: {scala}, fattore {2 ** (-1 / 12):.3f} a tasto")

# Cento cent fanno un semitono, 1200 cent un'ottava: la scala e' logaritmica.
ottava = frequenza(m + 12) / fm
cent = 1200 * np.log2(ottava)
print(f"dodici semitoni: rapporto {ottava:.1f}, {cent:.0f} cent")

# Vibrato: oscillazione in cent attorno alla nota (A e f_v: valori di esempio).
A, fv = 50.0, 5.5                     # profondita' (cent), frequenza (Hz)
tau = np.arange(0.0, durata, 0.001)   # tempo in secondi, un campione al ms
f0_tau = fm * 2.0 ** (A * np.sin(2 * np.pi * fv * tau) / 1200)

print(f"f0(tau) fra {f0_tau.min():.2f} e {f0_tau.max():.2f} Hz")
sopra, sotto = f0_tau.max() - fm, f0_tau.min() - fm
print(f"sopra la nota {sopra:+.2f} Hz, sotto {sotto:+.2f} Hz")
print(f"oscillazioni complete in {durata} s: {fv * durata:.1f}")

# Controllo: rimessa in cent, l'escursione massima torna A.
print(f"escursione massima in cent: {1200 * np.log2(f0_tau / fm).max():.1f}")
```

```text
nota MIDI 64: f_m = 329.63 Hz
dal la al MI: [440, 415, 392, 370, 349, 330], fattore 0.944 a tasto
dodici semitoni: rapporto 2.0, 1200 cent
f0(tau) fra 320.24 e 339.29 Hz
sopra la nota +9.66 Hz, sotto -9.38 Hz
oscillazioni complete in 1.28 s: 7.0
escursione massima in cent: 50.0
```

La nota 64 ha una frequenza di 329,63 Hz e si trova cinque tasti sotto il la,
con un fattore 0,944 a ogni tasto; dodici semitoni corrispondono a 1200 cent,
e a un rapporto di frequenza pari a 2. Il vibrato porta l'altezza fra 320,24
e 339,29 Hz, cioè 9,66 Hz sopra la nota e 9,38 sotto. Lo scarto è lo stesso in
cent, ma in hertz è un po’ maggiore sopra la nota che sotto. In 1,28 s, a 5,5
oscillazioni al secondo, le oscillazioni complete sono sette, e l'escursione
massima, riconvertita in cent, torna ai 50 cent della profondità.

## Cucire una voce: Vocaloid

Vocaloid 2 non apprende nulla dai dati {cite}`kenmochi2007vocaloid`. È composto
da tre parti: un editor della partitura, una libreria di voce e un motore di
sintesi. La voce che produce viene dalle registrazioni di una persona vera,
tagliate in frammenti e poi ricomposte.

`````{tab} Elementare
Una cantante entra in studio e registra, su note diverse, ogni passaggio fra
una consonante e una vocale, nei due versi, e ogni passaggio fra due vocali:
«ma», «mo», «am», «om», «ta», «at», «ao» e così via. Questi frammenti si
chiamano **difoni** (*diphones*). Per l'inglese ne servono circa duemila per
ogni altezza registrata, e la registrazione si ripete su più altezze: nella
libreria che Yamaha ha usato per una gara di canto sintetico le fasce d'altezza
erano tre.

Quando riceve un testo con la sua melodia, il programma compone la voce con i
difoni registrati. Prima trascrive il testo in suoni con un dizionario di
pronuncia; poi, per «amore», prende i difoni che servono e li mette in fila.
Questi pezzi, però, sono stati cantati su note diverse da quella richiesta e in
contesti diversi, e quindi non combaciano: messi in fila così come sono,
lascerebbero sentire le giunture. Per questo il programma porta ogni pezzo
all'altezza giusta, e più deve spostarlo, più lo deve modificare. Poi uniforma
il timbro attorno a ogni giuntura, in modo che il passaggio da un pezzo
all'altro si senta il meno possibile.

Le vocali lunghe sono un caso a parte, perché una «e» registrata per una
sillaba breve non si può semplicemente allungare. La libreria contiene perciò
anche registrazioni di vocali tenute, e il timbro di una vocale tenuta si
ottiene sfumando fra due campioni vicini, dall'uno all'altro. Infine, il
programma dispone ogni sillaba in modo che la vocale cominci sul battito e la
consonante parta prima.

Il programma sa soltanto scegliere i pezzi, spostarli in altezza e sfumarli, e
[non inventa mai un pezzo che la cantante non abbia cantato]{.pt-matita}. Per
avere una voce nuova serve una nuova sessione di registrazione.
`````

`````{tab} Superiore
La **libreria del cantante** è una base di dati di campioni, in prevalenza
difoni, estratti dal canto di persone vere. Per l'inglese vi sono registrate
tutte le combinazioni consonante-vocale, vocale-consonante e vocale-vocale, per
circa 2000 campioni a ogni altezza. La libreria usata dagli autori per il brano
presentato alla Synthesis of Singing Challenge contiene campioni in tre fasce
d'altezza. Vi sono inoltre le vocali tenute, che servono a riprodurre il
comportamento di una vocale prolungata; il timbro di una vocale tenuta si
ottiene interpolando gli inviluppi spettrali dei campioni vicini
{cite}`kenmochi2007vocaloid`.

Un dizionario di pronuncia trasforma il testo in una sequenza di simboli
fonetici. Il **motore di sintesi** seleziona poi i campioni, li concatena e
risolve due problemi, entrambi nel dominio della frequenza: convertire l'altezza
di ciascun campione e uniformare il timbro attorno alle giunture.
L'elaborazione segue questo schema: FFT, marcatura dei picchi, scalatura,
modifica delle ampiezze secondo l'inviluppo spettrale e trasformata inversa con
finestre sovrapposte.

Per cambiare l'altezza, lo spettro di potenza si divide in regioni, e ciascuna
regione si scala secondo il rapporto $R$ fra l'altezza richiesta e quella del
campione. La forma locale dello spettro attorno a ogni armonica, però, resta
com'è: i picchi si spostano senza allargarsi, e per questo gli autori parlano
di scalatura non lineare. Il timbro, invece, si modifica cambiando l'ampiezza
di ogni armonica. Il cambio d'altezza richiede anche una correzione della fase:
nell'ipotesi di armoniche perfette, cioè di frequenze esattamente multiple
della fondamentale, alla fase dell'armonica di indice $h$ si aggiunge a ogni
frame

$$
\Delta\varphi_h = 2\pi f_{\text{c}} (h+1)(R-1)\,\Delta\tau,
$$

dove $f_{\text{c}}$ è l'altezza originale del campione, $R$ il rapporto fra
l'altezza dopo la conversione e $f_{\text{c}}$, $\Delta\tau$ la durata di un
frame (con finestre sovrapposte, l'intervallo fra l'inizio di un frame e quello
del successivo); le armoniche sono numerate da zero, così che quella di indice
$h$ ha frequenza $(h+1)\,f_{\text{c}}$ {cite}`kenmochi2007vocaloid`.
Nell'articolo l'altezza del campione si chiama $f_0$, il rapporto $T$, l'indice
$i$ e la durata $\Delta t$. Qui i nomi sono diversi perché $f_0(\tau)$ indica
la fondamentale istantanea della voce, $T$ il numero dei passi della
diffusione, $i$ l'indice dei fonemi e $t$ il passo.

La partitura fissa la collocazione nel tempo: il motore dispone i campioni in
modo che l'attacco della vocale cada esattamente sul Note-On, l'istante in cui
la nota comincia, e anticipa la consonante. Dalla costruzione segue una
proprietà: niente è appreso dai dati, e ogni suono prodotto viene da un
campione registrato, spostato in altezza di un fattore $R$, raccordato ai
campioni vicini e, per le vocali tenute, interpolato fra due campioni. Ne segue
anche un limite, altrettanto strutturale: la copertura è quella della libreria,
e quanto più $R$ si allontana da 1, tanto più il campione va modificato per
adattarlo alla nota.
`````

## Dalla partitura al mel, con una rete

Le reti neurali svolgono lo stesso compito in un altro modo: invece di
conservare i frammenti di una voce, imparano dalle registrazioni di canto come
una partitura si trasforma in suono. Lo schema è quello del TTS in due stadi.
Nel primo stadio un modello acustico produce il mel-spettrogramma, la
tabella che indica, frame per frame, quanta energia ha il suono in ciascuna
banda di frequenza; la sezione {doc}`dal suono
alle feature </Audio/dal-suono-alle-feature>` descrive come lo si calcola. Nel
secondo stadio un vocoder, la rete che da quella tabella ricostruisce l'onda,
produce il suono.

DiffSinger è un modello acustico di questo tipo, e per produrre l'onda si
affida a un vocoder, Parallel WaveGAN. Dalla partitura genera un mel a 80
bande, calcolato su audio a 24 kHz con finestre di 512 campioni; da un frame al
successivo la finestra si sposta di 128 campioni, e questo spostamento si
chiama *hop* {cite}`liu2022diffsinger`. Due frame consecutivi distano quindi
$128/24000$ s, circa 5,3 millisecondi, e la frequenza dei frame è
$r = 187{,}5$ al secondo.

Nel canto cambia ciò che entra nel primo stadio. La sequenza dei fonemi viene,
come nel parlato, da un dizionario di pronuncia, ma le durate delle note
non vanno più stimate, perché le dà la partitura, e all'ingresso si aggiunge
l'altezza. La {numref}`fig-musica-sintesi-cantata` mostra in sequenza ciò che
entra e ciò che esce, per le tre note e le tre sillabe di «amore».

```{figure} ../figures/musica-sintesi-cantata.svg
:name: fig-musica-sintesi-cantata
:alt: Cinque fasce una sotto l’altra, con il tempo che scorre da sinistra a destra, collegate da frecce verso il basso. In alto la partitura e il testo: tre note, MIDI 64, 67 e 64 (l’ultima lunga il doppio), che portano le sillabe a, mo e re. Sotto i fonemi con le loro durate in frame: a 105, m 15, o 108, r 12, e 240; le due consonanti, in terracotta, cominciano un attimo prima della nota, così che la vocale cada sull’inizio della nota, e linee tratteggiate mostrano gli attacchi delle note. Poi l’altezza f0: un gradino a ogni nota e, sull’ultima nota tenuta, un’oscillazione regolare di vibrato. Poi il mel-spettrogramma, con otto armoniche che seguono la curva di f0 e due fasce colorate in corrispondenza delle consonanti. In basso l’onda prodotta dal vocoder, di ampiezza maggiore sulle vocali e minore sulle consonanti.
:width: 100%

Dalla partitura all'onda per «amore»: le note con le sillabe, i fonemi con le
durate in frame, la curva di $f_0$ con il vibrato sull'ultima nota, il mel, in
cui la fondamentale e i suoi multipli (le armoniche) seguono quella curva, e
l'onda del vocoder. Le linee tratteggiate sono gli attacchi delle note, su cui
cadono le vocali.
```

`````{tab} Elementare
Sullo schermo di un karaoke il testo scorre, le sillabe si accendono a tempo e
sopra di esse c'è il rigo delle note: il testo e la partitura sono già messi
insieme. Il modello acustico fa qualcosa di molto simile: mette insieme il
testo e la partitura per disegnare il mel, una specie di fotografia del suono,
in cui il tempo scorre in orizzontale e le altezze stanno in verticale, le
gravi in basso e le acute in alto. Ogni colonna
della fotografia è un istante di pochi millesimi di secondo: un frame.

Per prima cosa il modello scompone ogni sillaba nei suoi suoni, con l'aiuto di
un dizionario di pronuncia. Poi tiene acceso ogni suono per tante colonne
quante gliene spettano; la parte del modello che svolge questo compito si
chiama **regolatore di lunghezza**. Per «amore», la «a» resta accesa per 105
colonne e la «m» per 15. Infine, a ogni colonna il modello affianca l'altezza
che la voce deve avere in quel momento, e a partire da queste informazioni la
rete disegna il mel.

La partitura, però, non contiene tutte le informazioni. Non dice quanto dura
ogni suono all'interno della sillaba: nel karaoke la sillaba resta accesa per
tutta la nota, mentre la cantante la divide fra consonante e vocale. Manca anche
il modo in cui la voce scivola da una nota all'altra, perché il rigo è fatto di
gradini. Nelle prove degli autori di DiffSinger queste informazioni venivano
dalla registrazione vera, vibrato compreso, e il modello non doveva
indovinarle. VISinger, invece, aggiunge due stimatori: uno indovina quanto dura
ciascun suono, come frazione della sua nota, e l'altro disegna la curva
dell'altezza, colonna per colonna.

Resta il passaggio dal disegno all'onda, di cui si occupa il vocoder. Il
vocoder ha imparato sui mel veri, ma durante l'uso riceve quelli prodotti dal
primo stadio, che sono un po’ diversi. È come un copista che si è esercitato
sugli originali e poi si trova a lavorare su copie imperfette. Il problema
riguarda anche DiffSinger; VISinger, invece, lo evita: elimina il disegno
intermedio e produce direttamente l'onda.
`````

`````{tab} Superiore
Il modello acustico di DiffSinger codifica la sequenza dei fonemi con un
{doc}`Transformer </Transformers/architettura>`, che produce un vettore
$\mathbf{e}_i$ per ogni fonema $i$. Un **regolatore di lunghezza** (*length
regulator*) espande poi questa sequenza fino alla lunghezza del mel secondo le
durate, ripetendo $\mathbf{e}_i$ per $d_i$ frame, con $\sum_i d_i = n$. Il
meccanismo è quello descritto per FastSpeech 2 {cite}`ren2021fastspeech`, con
una differenza: nel parlato un modello predice le $d_i$, mentre nel canto la
partitura fissa la durata $b_j$ di ogni nota, e resta da stabilire quanti frame
spettino a ciascun fonema. L'altezza entra come un indice, che viene tradotto
in un embedding e sommato alla sequenza espansa.

Negli esperimenti degli autori, condotti su 117 canzoni pop cinesi di una sola
cantante, durate e altezza vengono dalla registrazione stessa: le durate dei
fonemi da un allineatore forzato, l'altezza dalla $f_0$ estratta dall'onda
{cite}`liu2022diffsinger`. In quegli esperimenti il vibrato arriva al
modello già contenuto nella $f_0$, e il modello non lo genera.

VISinger parte invece dalle note e da un'osservazione sullo schema a due stadi:
il vocoder si addestra sul mel vero, ma durante l'uso riceve quello predetto, e
fra addestramento e uso c'è una differenza di distribuzione
{cite}`zhang2022visinger`. Lo scarto riguarda anche DiffSinger, che usa un
Parallel WaveGAN preaddestrato, cioè addestrato separatamente, e durante l'uso
gli passa i mel prodotti dal modello acustico {cite}`liu2022diffsinger`.

Per evitare lo scarto, VISinger riprende l'architettura end-to-end di VITS
{cite}`kim2021vits`. VITS è un autoencoder variazionale condizionale, con un
encoder a posteriori che legge lo spettrogramma lineare, un prior reso più
flessibile da un normalizing flow e un decoder che genera l'onda, addestrato in
modo avversario. VISinger adatta questa architettura al canto in tre punti: la
rete del prior lavora a livello di frame e non di fonema; un predittore di
$f_0$ guida la rete del prior; il predittore di durata stima, per il fonema
$i$, il rapporto

$$
\rho_i = \frac{d_i}{b_{j(i)}}
$$

fra il suo numero di frame e quello della nota $j(i)$ che porta la sua sillaba.
La durata si ricava come $\hat{d}_i = \hat{\rho}_i\, b_{j(i)}$, e la perdita
confronta $\hat{d}_i$ con la durata vera $d_i$. Gli autori chiamano questa
scelta **normalizzazione per nota**, e la motivano così: la durata della nota,
scritta nella partitura, è un'informazione a priori sulla durata dei fonemi.
La nota fornisce dunque la scala, e alla rete resta da stimare soltanto una
frazione. Nell'articolo la durata della nota si chiama $d_N$ e il rapporto $r$,
lettera che qui indica la frequenza dei frame.
`````

Tre note, con le sillabe «a», «mo» e «re», bastano a mostrare le durate in
frame e il lavoro del regolatore di lunghezza, che ripete ogni fonema per i
suoi frame. Mostrano anche la durata di ogni fonema come frazione della nota
che porta la sua sillaba. Le consonanti seguono la regola di Vocaloid e
anticipano la vocale; le loro durate, 80 e 64 millisecondi, sono scelte per
l'esempio.

```python
import numpy as np

FPS = 24000 / 128          # frame al secondo del mel (24 kHz, hop 128)

# Tre note (inizio e durata in secondi) con le sillabe a-mo-re. Di ogni
# sillaba: i fonemi, e per le consonanti la durata in secondi.
note = [(0.00, 0.64), (0.64, 0.64), (1.28, 1.28)]
sillabe = [[("a", None)],
           [("m", 0.08), ("o", None)],
           [("r", 0.064), ("e", None)]]

# L'attacco della vocale cade sull'inizio della nota: la consonante parte
# prima e si prende la coda della nota precedente.
fonemi, confini = [], []
for (inizio, _), sillaba in zip(note, sillabe):
    istante = inizio - sum(d for _, d in sillaba if d)
    for nome, d in sillaba:
        fonemi.append(nome)
        confini.append(istante)
        istante += d or 0.0           # la vocale arriva al confine dopo
confini.append(note[-1][0] + note[-1][1])

frame = np.rint(np.array(confini) * FPS).astype(int)
durate = np.diff(frame)               # frame di ogni fonema
print(f"{FPS} frame al secondo")
for f, a, d in zip(fonemi, frame[:-1], durate):
    print(f"{f:>2}  dal frame {a:3d}  durata {d:3d} frame")

# Regolatore di lunghezza: ogni fonema si ripete per i suoi frame.
indici = np.repeat(np.arange(len(fonemi)), durate)
print("frame totali:", len(indici), "(la partitura dura", frame[-1], "frame)")

# Durata di ogni fonema come frazione della nota che porta la sillaba.
lunga = [int(round(d * FPS)) for _, d in note]
nota_di = [0, 1, 1, 2, 2]
rapporti = [round(float(d) / lunga[j], 3) for d, j in zip(durate, nota_di)]
print("fonema/nota:", rapporti)

# La somma dei rapporti, nota per nota (la consonante conta nella sua sillaba).
somme = [round(sum(r for r, j in zip(rapporti, nota_di) if j == k), 3)
         for k in range(len(note))]
print("somma per nota:", somme)
```

```text
187.5 frame al secondo
 a  dal frame   0  durata 105 frame
 m  dal frame 105  durata  15 frame
 o  dal frame 120  durata 108 frame
 r  dal frame 228  durata  12 frame
 e  dal frame 240  durata 240 frame
frame totali: 480 (la partitura dura 480 frame)
fonema/nota: [0.875, 0.125, 0.9, 0.05, 1.0]
somma per nota: [0.875, 1.025, 1.05]
```

Le cinque durate sommano a 480 frame, pari a 2,56 s, che è la lunghezza della
partitura. La «a» dura 105 frame e non 120, perché la «m» di «mo» le ha tolto
gli ultimi 15; allo stesso modo la «o» ne ha 108, dato che la «r» di «re» ne ha
presi 12. I rapporti misurano ogni fonema rispetto alla nota della sua
sillaba: la «m» dura un ottavo della nota di «mo», la «r» un ventesimo di
quella di «re», e le vocali durano dall’87,5 al 100 per cento della propria
nota.

La convenzione dell'esempio è mista, e le somme lo mostrano. Le consonanti
prendono i frame dalla nota precedente, ma si misurano sulla nota della propria
sillaba; per questo i rapporti dei fonemi di una stessa nota non sommano a 1.
Per «mo» fanno 0,125 + 0,9 = 1,025, per «re» 0,05 + 1 = 1,05, per «a» soltanto
0,875. VISinger misura ogni fonema sulla nota «corrispondente», ma non dice come
tratti una consonante che comincia nella nota precedente
{cite}`zhang2022visinger`.

I rapporti, inoltre, dipendono dal tempo musicale, la velocità di
esecuzione. Se si esegue il brano due volte più lentamente, le note raddoppiano
la loro durata, mentre le consonanti dell'esempio, che hanno una durata fissa
in secondi, restano uguali, e il rapporto della «m» si dimezza. Il predittore
di durata di VISinger deve imparare proprio questa dipendenza.

## Partire da un mel sfocato: la diffusione poco profonda

Una rete che genera il mel si addestra confrontando il mel prodotto con quello
vero, e la misura dell'errore, la funzione di perdita, determina che cosa
la rete impara. La stessa partitura, però, si può cantare in molti modi
diversi. Con le due misure più semplici, la differenza in valore assoluto (L1)
e il suo quadrato (L2), alla rete conviene collocarsi nel mezzo: impara un mel
che sta fra quelli plausibili senza coincidere con nessuno di essi, e il
risultato è sfocato. Gli autori di DiffSinger attribuiscono questo difetto al
fatto che quelle perdite presuppongono una sola risposta giusta,
l'ipotesi unimodale {cite}`liu2022diffsinger`.

Le alternative a queste perdite hanno ciascuna il proprio limite. Con una
{doc}`rete avversaria </GAN/come-funziona>`, in cui un generatore impara in
competizione con un discriminatore che cerca di riconoscere i falsi, i mel
risultano più nitidi, ma l'addestramento è instabile {cite}`liu2022diffsinger`.
La {doc}`diffusione </ModelliDiffusione/come-funziona>`, che costruisce il mel
togliendo il rumore un passo alla volta, sa rappresentare anche molte risposte
diverse e ugualmente valide (una distribuzione con più mode), ma richiede
molti passi.

DiffSinger sceglie la diffusione e ne accorcia il percorso. Il processo
inverso, quello che toglie il rumore, non parte dal rumore puro, al passo $T$,
ma da un passo intermedio $k < T$: il suo punto di partenza è un mel sfocato a
cui si aggiunge rumore fino a quel passo. Gli autori chiamano questo
procedimento **diffusione poco profonda** (*shallow diffusion*).

`````{tab} Elementare
Hai due fotografie dello stesso volto: una nitida e una sfocata, che è la media
di molte pose. Su tutte e due lasci cadere un velo di nebbia che si infittisce
un passo alla volta, per cento passi in tutto. Dopo pochi passi le distingui
ancora. Verso la metà la nebbia ha coperto i dettagli fini, e la sfocata non si
distingue più dalla nitida; alla fine, in nessuna delle due si vede più niente.

Le due fotografie rappresentano due mel, le fotografie del suono. La
nitida è il mel di una cantante vera; la sfocata è il mel prodotto da una rete
semplice, che mescola i tanti modi di cantare la stessa partitura come la
fotografia sfocata mescola le pose.

Un restauratore, a cui si dice ogni volta di chi è il volto, ha imparato a
togliere la nebbia dalle fotografie nitide, passo dopo passo, ed è diventato
bravissimo. Per fargli generare un volto si potrebbe partire da una nebbia
completa e fargli compiere tutti i cento passi. DiffSinger procede in modo
diverso. Prima una rete semplice prepara la fotografia sfocata, l'unica che sa
produrre; poi la si copre di nebbia fino al passo 54, e non fino al 100, e il
restauratore riparte da lì. Può farlo perché, a quel punto, la nebbia sopra la
sfocata e quella sopra la nitida non si distinguono: il restauratore non può
sapere se sta ripulendo la sfocata o la nitida, e alla fine restituisce una
fotografia nitida. In questo modo risparmia quarantasei passi su cento.

Il passo da cui ripartire va scelto con cura, e dipende da quanto la sfocata è
lontana dalla nitida: più è lontana, più nebbia serve per renderle
indistinguibili. Se la nebbia è troppo rada, i difetti della sfocata passano
nel risultato; se è più fitta del necessario, il restauratore rifà un lavoro
inutile.

Un modo per trovare il passo giusto si basa su un confronto. Nemmeno la nebbia
completa, da cui il restauratore partirebbe di solito, è identica a una
fotografia velata per cento passi: in quella fotografia resta ancora una
traccia del volto, anche se l'occhio non la vede più. È uno scarto che il
restauratore tollera già. Il passo giusto è allora il primo in cui le due
fotografie velate differiscono fra loro non più di quanto la nebbia completa
differisca da una fotografia velata per cento passi. Da quel passo in poi,
partire dalla sfocata non è peggio che partire dalla nebbia completa.

Il passo giusto si può trovare anche con una seconda rete, che osserva le due
fotografie sotto la nebbia e prova a dire qual è la sfocata: è il primo passo
in cui la rete non ci riesce più. In alternativa lo si sceglie a mano,
guardando i risultati su alcune fotografie di prova. Una volta scelto il passo,
il tempo di calcolo diminuisce quasi in proporzione ai passi risparmiati.
`````

`````{tab} Superiore
Siano $\mathbf{x}_0$ il mel vero e
$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ un rumore
gaussiano standard. Il processo diretto è quello di DDPM
{cite}`ho2020denoising`:

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},
$$

dove $t$ è il passo intero, da 1 a $T$, come nella sezione sul funzionamento
della diffusione, e $\bar{\alpha}_t = \prod_{s \le t}(1-\beta_s)$. Non si
tratta del $t$ continuo fra 0 e 1 del {doc}`flow matching
</ModelliDiffusione/flow-matching>`, benché anche quello indichi l'avanzamento
verso il rumore. DiffSinger usa un calendario lineare di $\beta_t$ da
$10^{-4}$ a $0{,}06$ e $T = 100$ {cite}`liu2022diffsinger`.

Un decoder ausiliario, addestrato con la perdita L1, produce a partire dalla
partitura un mel sfocato $\tilde{\mathbf{x}}$. Con la perdita L2 il
minimizzante è la media condizionata, con la L1 è la mediana (componente per
componente); quando $p(\mathbf{x}_0 \mid \text{partitura})$ è multimodale,
entrambe tendono a cadere fra le mode. È questo l’*over-smoothing* di cui
parlano gli autori.

La diffusione poco profonda aggiunge rumore a $\tilde{\mathbf{x}}$ con lo
stesso processo diretto, ma soltanto fino al passo $k < T$:

$$
\mathbf{x}_k = \sqrt{\bar{\alpha}_k}\,\tilde{\mathbf{x}} + \sqrt{1-\bar{\alpha}_k}\,\boldsymbol{\epsilon},
$$

e da lì fa partire il processo inverso, con la rete
$\boldsymbol{\epsilon}_\theta$ condizionata dalla partitura, per $k$ passi
invece di $T$; in addestramento, infatti, la rete vede soltanto i passi da 1 a
$k$. La sostituzione è lecita se la legge di partenza,
$q(\mathbf{x}_k \mid \tilde{\mathbf{x}})$, è vicina a quella che il processo
inverso ha visto in addestramento. Gli autori descrivono questa condizione come
un'intersezione fra le traiettorie di diffusione del mel vero e di quello
sfocato.

Nell'appendice della versione arXiv la condizione diventa un numero, calcolato
su una coppia di mel. Al passo $t$ le due leggi
$q(\mathbf{x}_t \mid \mathbf{x}_0)$ e $q(\mathbf{x}_t \mid \tilde{\mathbf{x}})$
sono gaussiane con la stessa covarianza $(1-\bar{\alpha}_t)\mathbf{I}$, e la
divergenza di Kullback-Leibler che le separa vale

$$
D_{\mathrm{KL}}(t) = \frac{\bar{\alpha}_t}{2\,(1-\bar{\alpha}_t)}\,\lVert \mathbf{x}_0 - \tilde{\mathbf{x}} \rVert^2
= \tfrac12\,\mathrm{SNR}(t)\,\lVert \mathbf{x}_0 - \tilde{\mathbf{x}} \rVert^2 ,
$$

dove $\mathrm{SNR}(t) = \bar{\alpha}_t/(1-\bar{\alpha}_t)$ è il rapporto
segnale-rumore al passo $t$, cioè il quadrato del coefficiente del segnale
diviso per la varianza del rumore accumulato. Questa quantità coincide con il
rapporto fra le varianze del segnale e del rumore solo se le componenti del mel
hanno varianza unitaria.

Durante l'uso, però, $\mathbf{x}_0$ non è noto, e la legge che il processo
inverso ha visto in addestramento, per una data partitura, è la marginale

$$
q(\mathbf{x}_t \mid \text{partitura})
= \mathbb{E}_{\mathbf{x}_0}\big[\, q(\mathbf{x}_t \mid \mathbf{x}_0) \,\big],
$$

dove la media è presa sui mel veri compatibili con quella partitura. La
divergenza calcolata a coppie permette di controllare anche questa marginale:
per la convessità congiunta della divergenza di Kullback-Leibler
(disuguaglianza di Jensen) si ha

$$
D_{\mathrm{KL}}\big(q(\mathbf{x}_t \mid \text{partitura})
\,\big\|\, q(\mathbf{x}_t \mid \tilde{\mathbf{x}})\big)
\le \mathbb{E}_{\mathbf{x}_0}\big[D_{\mathrm{KL}}(t)\big],
$$

e quindi, se la divergenza a coppie è piccola in media, anche le due leggi di
partenza sono vicine.

[La divergenza diminuisce al crescere del passo, perché il rapporto
segnale-rumore decresce]{.pt-matita}, e l'intersezione si apre dove
$\mathrm{SNR}(t)$ è abbastanza piccolo da compensare la distanza fra i due mel.
La posizione del passo giusto dipende da questa distanza. Poiché la
norma somma i contributi di tutte le componenti, cresce con la dimensione del
mel e con lo scarto fra i due mel, e $k$ va determinato di nuovo per ogni
coppia di decoder ausiliario e dati.

Nell'appendice gli autori propongono il criterio più semplice: il più piccolo
$t$ in cui la divergenza, in media sui mel di validazione, non supera quella
fra $q(\mathbf{x}_T \mid \mathbf{x}_0)$ e la gaussiana standard
$\mathcal{N}(\mathbf{0}, \mathbf{I})$, cioè lo scarto che il processo completo
accetta già quando parte dal rumore puro. Nel testo principale usano invece un
**predittore di confine** (*boundary predictor*), un classificatore
addestrato a dire se un mel con il rumore del passo $t$ proviene dal mel vero o
da quello sfocato; $k$ è il passo a partire dal quale il classificatore non li
distingue più. Il passo si può anche scegliere a mano sui dati di validazione;
nel loro esperimento vale $k = 54$.

La rete che toglie il rumore (il *denoiser*) è una WaveNet non causale di 20
blocchi convoluzionali a 256 canali. Nello studio di ablazione degli autori,
togliere il meccanismo della diffusione poco profonda fa perdere 0,500 punti di
CMOS, il punteggio di preferenza in un confronto appaiato
{cite}`liu2022diffsinger`. La misura è stata presa con le durate dei fonemi e
la $f_0$ estratte dalle registrazioni (con il Montreal Forced Aligner e con
Parselmouth), quindi con il vibrato fornito al modello e non generato da esso.
`````

Il calcolo usa due colonne di mel d'esempio: una «vera» e la stessa colonna
sfocata con una media mobile. Il calendario è quello lineare di DiffSinger, in
cui la varianza del rumore aggiunto a ogni passo cresce in linea retta. A ogni
passo si calcola il rapporto segnale-rumore, che dice quanto resta del mel
rispetto al rumore accumulato. Si calcola anche la {doc}`divergenza di
Kullback-Leibler
</Matematica/teoria-informazione>` fra le due colonne coperte di rumore, che
vale zero solo quando le due distribuzioni coincidono; qui si misura in nat,
perché si usa il logaritmo naturale al posto di quello in base 2. Il passo da
cui partire si cerca con il criterio che gli autori propongono in appendice: è
il primo in cui la divergenza fra le due colonne non supera quella fra il mel
vero alla fine del processo completo e il rumore puro.

```python
import numpy as np

# Calendario lineare di DiffSinger: T = 100 passi, beta da 1e-4 a 0,06.
T, k = 100, 54
beta = np.linspace(1e-4, 0.06, T)
alfa_barra = np.cumprod(1.0 - beta)   # alfa_barra[t-1] e' \bar{alpha}_t
snr = alfa_barra / (1.0 - alfa_barra)

for t in (10, 30, k, T):
    print(f"t = {t:3d}   alfa_barra = {alfa_barra[t-1]:.4f}"
          f"   SNR = {snr[t-1]:.4f}")

# Una colonna di mel "vera" (80 bande) e la stessa colonna sfocata da una
# media mobile a tre punti. Sono dati di esempio; i bordi restano fuori.
bande = np.arange(80)
x0 = 0.5 * np.sin(bande / 3.0) + 0.3 * np.sin(bande * 1.3)
sfocata = np.convolve(x0, [0.25, 0.5, 0.25], mode="same")
x0, sfocata = x0[1:-1], sfocata[1:-1]
d2 = np.sum((x0 - sfocata) ** 2)
print(f"distanza al quadrato fra le due colonne: {d2:.3f}")

# Al passo t le due colonne diventano due gaussiane con la stessa varianza e
# medie che differiscono di sqrt(alfa_barra) * (x0 - sfocata): la loro KL vale
# 1/2 * SNR(t) * d2.
kl = 0.5 * snr * d2
for t in (10, 30, k, T):
    print(f"t = {t:3d}   KL = {kl[t-1]:.3f} nat")

# Criterio dell'appendice: il primo passo in cui la KL non supera quella fra
# q(x_T | x0) e N(0, I), che vale (a (|x0|^2 - dim) - dim log(1 - a)) / 2 con
# a = alfa_barra al passo T e dim componenti.
a, dim = alfa_barra[-1], len(x0)
soglia = 0.5 * (a * (np.sum(x0 ** 2) - dim) - dim * np.log(1.0 - a))
primo = int(np.argmax(kl <= soglia)) + 1
print(f"KL fra x_T e il rumore puro: {soglia:.3f} nat")
print(f"primo passo con KL non superiore: t = {primo}")
```

```text
t =  10   alfa_barra = 0.9721   SNR = 34.8601
t =  30   alfa_barra = 0.7651   SNR = 3.2564
t =  54   alfa_barra = 0.4144   SNR = 0.7078
t = 100   alfa_barra = 0.0465   SNR = 0.0488
distanza al quadrato fra le due colonne: 0.481
t =  10   KL = 8.384 nat
t =  30   KL = 0.783 nat
t =  54   KL = 0.170 nat
t = 100   KL = 0.012 nat
KL fra x_T e il rumore puro: 0.351 nat
primo passo con KL non superiore: t = 42
```

Il rapporto segnale-rumore vale 0,71 al passo 54 e 0,049 al passo 100, dove il
segnale è quasi del tutto coperto dal rumore. Nell'esempio la divergenza scende
da 8,4 nat al passo 10 a 0,17 al passo 54, e a 0,012 al passo 100. La soglia
del criterio, cioè la divergenza fra il mel vero dopo tutti i cento passi e il
rumore puro, vale 0,351 nat, e dal passo 42 in poi la divergenza fra le due
colonne non la supera più. Da quel passo, secondo l'interpretazione degli
autori, partire dalla colonna sfocata non è peggio che partire dal rumore.

Se la distanza fra i due mel fosse minore, il passo sarebbe più basso; se fosse
maggiore, sarebbe più alto. Nell'esperimento di DiffSinger, condotto su dati
veri e con il predittore di confine (un classificatore che prova a
distinguere il mel vero da quello sfocato sotto il rumore), il passo vale 54.

Resta da considerare il tempo di calcolo. Se tutto il calcolo avviene nel ciclo
dei passi, eseguendone $k$ invece di $T$ il tempo dovrebbe ridursi nello
stesso rapporto. Gli autori misurano il **fattore di tempo reale**
(*real-time factor*), cioè i secondi di calcolo necessari per ogni secondo di
audio generato, e dichiarano 0,348 senza la diffusione poco profonda e 0,191
con essa. Queste misure sono prese con le durate e l'altezza estratte dalle
registrazioni vere, quindi con il vibrato già fornito al modello e non
generato.

```python
# Valori dichiarati dagli autori di DiffSinger: T = 100 passi, k = 54, e il
# fattore di tempo reale (secondi di calcolo per secondo di audio).
T, k = 100, 54
rtf_completo, rtf_poco_profonda = 0.348, 0.191

print(f"passi: {k}/{T} = {k / T:.3f}")
rapporto = rtf_poco_profonda / rtf_completo
print(f"tempo: {rtf_poco_profonda}/{rtf_completo} = {rapporto:.3f}")
print(f"risparmio di tempo: {1 - rapporto:.1%}")
```

```text
passi: 54/100 = 0.540
tempo: 0.191/0.348 = 0.549
risparmio di tempo: 45.1%
```

I passi si riducono al 54 per cento e il tempo al 54,9 per cento: il 45,1 per
cento di tempo risparmiato è quasi quanto lasciavano prevedere i quarantasei
passi tolti su cento. Il tempo resta di poco sopra la proporzione dei passi,
come ci si aspetta se non tutto il calcolo avviene nel ciclo: la versione poco
profonda, ad esempio, deve eseguire in più il decoder ausiliario, la rete
semplice che prepara il mel sfocato. Quanto pesi la parte del calcolo che non
dipende dai passi, però, non si può stabilire con due sole misure.

## ACE Studio: la partitura e il testo come ingresso

ACE Studio, un prodotto della società TimeDomain, riceve una melodia in formato
MIDI e un testo e ne ricava una voce cantata. I suoi ingressi sono i due fogli
di Vocaloid e di DiffSinger, il testo e la partitura. Secondo il sito del
produttore, l'utente controlla ogni frase, le inflessioni dell'altezza, il
vibrato e le sfumature espressive. Le inflessioni e il vibrato agiscono sulla
curva dell'altezza. Il motore, dice ancora il sito, è addestrato su
registrazioni concesse in licenza da cantanti veri.

L'architettura, invece, non è pubblicata: nessun articolo e nessun rapporto
tecnico la descrive. Per questo non si può dire se sia a due stadi, end-to-end
(dalla partitura all'onda in un passaggio solo, come VISinger) o basata
sulla diffusione. Si può dire soltanto che il problema che affronta è lo stesso
di DiffSinger e VISinger.

Insieme a StepFun, il gruppo di ACE Studio dirige anche il progetto ACE-Step,
il modello aperto che genera la canzone intera {cite}`gong2025acestep`.
ACE-Step riceve etichette di stile e un testo, senza partitura, e produce
insieme la voce e l'accompagnamento; come ci riesca è l'argomento della sezione
dedicata alla {doc}`diffusione sull'intera canzone
</GenerazioneMusica/tutta-la-canzone-insieme>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Chi canta segue una partitura, che assegna a ogni sillaba una nota, con la
  sua altezza e la sua durata. Per questo la domanda di ogni canzone, in quale
  istante cada ciascuna sillaba, con la partitura ha già una risposta.
- Il canto ha caratteristiche che il parlato non ha: le vocali tenute a lungo,
  l'altezza che oscilla attorno alla nota (il vibrato) e la vocale che cade sul
  battito, con la consonante che parte prima.
- Vocaloid 2, il motore del 2007, compone la voce con frammenti registrati da
  una cantante vera: porta ogni frammento all'altezza della nota e uniforma le
  giunture. Non impara nulla e non inventa nessun suono che la cantante non
  abbia cantato.
- Una rete impara dalle registrazioni come una partitura si trasforma in
  suono. Ogni suono resta acceso per le colonne del mel che gli spettano, e in
  VISinger due stimatori indovinano la durata dei suoni e la curva
  dell'altezza.
- DiffSinger non parte dalla nebbia completa, ma da un mel sfocato coperto di
  nebbia fino al passo 54: compie così 54 passi invece di 100, e il tempo di
  calcolo diminuisce quasi nella stessa proporzione.
- ACE Studio ricava una voce cantata da una melodia in MIDI e da un testo; il
  suo motore non è descritto in nessuna pubblicazione.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Nel canto la partitura fissa il numero di frame $b_j$ di ogni nota e il
  suo numero MIDI $m$, con $f_m = 440 \cdot 2^{(m-69)/12}$; il vibrato è
  $f_0(\tau) = f_m \cdot 2^{A\sin(2\pi f_v\tau)/1200}$, con escursione
  simmetrica in cent. L'attacco della vocale cade sull'inizio della nota e la
  consonante lo anticipa. Rispetto al parlato, il canto modifica fonemi, durate
  e prosodia.
- Vocaloid 2, il motore del 2007 {cite}`kenmochi2007vocaloid`, concatena
  difoni (circa 2000 per altezza) e opera nel dominio della frequenza:
  conversione d'altezza per regioni dello spettro, correzione della fase,
  uniformazione del timbro alle giunture. Nulla è appreso dai dati, e la
  copertura è quella della libreria.
- DiffSinger codifica i fonemi, espande la sequenza con il regolatore di
  lunghezza ($\sum_i d_i = n$), somma l'altezza e genera un mel a 80 bande;
  nei suoi esperimenti durate e $f_0$ vengono dalla registrazione, vibrato
  compreso. VISinger è un modello end-to-end costruito su VITS: parte dalle
  note e predice $f_0$ e il rapporto $\rho_i = d_i/b_{j(i)}$.
- La diffusione poco profonda parte da $\mathbf{x}_k$ ottenuto dal mel sfocato
  del decoder L1, e la rete inversa si addestra sui soli passi da 1 a $k$. È
  lecita quando la divergenza a coppie $D_{\mathrm{KL}}(k) =
  \tfrac12\mathrm{SNR}(k)\,\lVert\mathbf{x}_0-\tilde{\mathbf{x}}\rVert^2$ è
  piccola in media sui dati: per la disuguaglianza di Jensen, la media maggiora
  la divergenza fra le marginali. Con $k = 54$ su $T = 100$ il tempo scende
  quasi nel rapporto dei passi (0,191 contro 0,348 secondi per secondo di
  audio).
- ACE Studio (TimeDomain) trasforma una melodia MIDI e un testo in voce
  cantata; il motore non è pubblicato. Il gruppo che lo sviluppa dirige,
  insieme a StepFun, il progetto ACE-Step {cite}`gong2025acestep`.
```
`````

Quando c'è una partitura, la posizione di ogni sillaba nel tempo è un dato, e
il regolatore di lunghezza si limita a ricopiarla nei frame. Se invece la
canzone si genera a partire da un testo, questo dato manca, e da qui parte la
sezione sulla {doc}`canzone come sequenza di
token </GenerazioneMusica/la-canzone-come-linguaggio>`.

---
titolo_ricerca: "Sintesi vocale (TTS): dal testo al parlato"
descrizione: "Come si fa parlare una macchina: normalizzazione del testo, dal
  grafema al fonema, TTS neurale in due stadi, qualità della voce e rischio dei
  cloni."
---
# La voce sintetica: dal testo al parlato

New York, estate del 1939. Nel padiglione della Bell all'Esposizione universale
una giovane donna siede a una console che ricorda un piccolo organo, con
quattordici tasti sotto le dita, una barra sotto il polso e un pedale sotto il
piede. Il presentatore le rivolge una domanda, la donna muove le dita e dagli
altoparlanti esce una voce che risponde: una voce gommosa, un po’ subacquea, ma
comprensibile.

La voce non è una registrazione: il **Voder** di Homer Dudley, ingegnere dei
Bell Labs, la *genera* sul momento. I tasti regolano l'energia alle varie
altezze sonore, dalle più gravi alle più acute. La barra sceglie fra le due
sorgenti di suono contenute nella macchina: il ronzio, che sta alla base delle
vocali, e il soffio, che sta alla base di consonanti come la «s». Puoi sentire
la differenza appoggiando una mano sulla gola e pronunciando prima *aaa* e poi
*sss*: il primo suono fa vibrare la gola sotto le dita, il secondo no. Il
pedale, infine, controlla l'intonazione.

La voce, quindi, si *suona* letteralmente, come uno strumento. Gli ingegneri
della Bell scrivono che per imparare a suonarla bene serve «circa un anno»: sei
mesi per imparare a produrre tutti i suoni e altri sei per renderli naturali.
Per manovrare la console, a New York e poi a San Francisco, furono addestrate
ventiquattro operatrici, scelte fra oltre trecento centraliniste.

Quasi novant'anni dopo, la **sintesi vocale** (TTS, *Text-to-Speech*) legge ad
alta voce le indicazioni stradali, gli audiolibri e i messaggi che arrivano
mentre guidiamo. Il problema è lo stesso del Voder: produrre da zero un'onda di
pressione, cioè aria che vibra, che l'orecchio accetti come voce umana. Cambia
però chi comanda la voce: nel Voder era una persona, tasto per tasto, mentre
oggi si parte da un testo scritto e a produrre l'onda sono le reti neurali.

## Il viaggio inverso

Il riconoscimento vocale procede in una sola direzione, dall'onda al testo:
trasforma il suono in numeri, i numeri in uno spettrogramma e lo spettrogramma
in parole. La sintesi vocale compie lo stesso viaggio in senso inverso, e il
punto d'incontro dei due viaggi è lo spettrogramma log-mel costruito in
{doc}`Dal suono alle feature </Audio/dal-suono-alle-feature>`, che negli
articoli sulla sintesi si chiama **mel-spettrogramma** (*mel spectrogram*):
quell'immagine a bande che dice, istante per istante, quanta energia c'è a
ciascuna altezza sonora. L'altezza è misurata come la percepisce l'orecchio
e non come la misurerebbe uno strumento, ed è questo il significato del
«mel» davanti a «spettrogramma». L'ASR parte dal mel-spettrogramma per
arrivare alle parole; il TTS lo ricava dalle parole, e da esso ricostruisce
l'onda ({numref}`fig-tts-pipeline`).

Il tipo di immagine è lo stesso, ma le immagini dei due viaggi non sono
intercambiabili: riconoscimento e sintesi le calcolano con finestre e passi
diversi, e per questo il mel-spettrogramma prodotto da un sintetizzatore non va
dato in ingresso a un riconoscitore.[^stesso-tipo]

```{figure} ../figures/tts-pipeline.svg
:name: fig-tts-pipeline
:alt: "Diagramma di flusso della sintesi vocale: il testo «Sono le 9:30» entra nel primo blocco e attraversa quattro tappe, la normalizzazione che lo scioglie in «nove e trenta», la conversione in fonemi, il modello acustico che produce il mel-spettrogramma e il vocoder; in fondo esce un'onda sonora pronunciata."
:width: 95%

Le tappe dal testo alla voce. Prima il testo si riscrive come va pronunciato
(«9:30» diventa «nove e trenta»), poi lo si converte nei suoni della lingua, da
quei suoni si costruisce l'immagine a bande del parlato e infine l'immagine
ridiventa un'onda che si può ascoltare.
```

Anche il modello acustico, pur conservando lo stesso nome, lavora in senso
inverso. Nel riconoscimento era il componente che, ascoltando il suono,
stabiliva quali suoni contenesse; nella sintesi è il componente che, letto il
testo, decide quali suoni *produrre*.

Perché servono tante tappe, invece di passare direttamente dal testo all'onda?
La ragione è che l'onda è lunghissima. In un computer l'onda è una sequenza di
campioni, cioè la pressione dell'aria misurata a intervalli regolari, migliaia
di volte al secondo: è la stessa sequenza da cui partono
{doc}`I modelli di riconoscimento </SpeechRecognition/modelli-asr>`.

Ad esempio, in Tacotron 2, il modello di sintesi di riferimento, un secondo di
parlato corrisponde a $24\,000$ campioni in sequenza. Lo stesso
secondo, rappresentato come mel-spettrogramma, occupa $80$ colonne, una ogni
$12{,}5$ millesimi di secondo. Si noti che il rapporto fra i due, $300$, non
misura quanti numeri si risparmiano: ogni colonna contiene a sua volta $80$
bande, quindi i numeri sono $6400$ contro $24\,000$, cioè un fattore $3{,}75$.
[Il rapporto misura invece quanti passi si devono compiere uno dopo l'altro, ed
è questo il numero che conta quando ogni decisione deve attendere la
precedente]{.pt-matita}. (Che bande e colonne siano tutte e due ottanta è una
coincidenza dei parametri di Tacotron 2.)

Per questo motivo il lavoro si divide in due. Prima si decide *quali suoni*
produrre e *con quale ritmo*, lavorando sulle ottanta colonne al secondo del
mel-spettrogramma, che sono abbastanza poche da poter essere considerate tutte
insieme. Poi un modello specializzato, il *vocoder*, aggiunge il dettaglio fine
dell'onda. Prima ancora di decidere i suoni, però, bisogna preparare il testo.

## Mettere ordine nel testo: la normalizzazione

Il testo scritto contiene molti simboli che nessuno pronuncia così come sono
scritti: numeri, date, sigle, abbreviazioni. Prima di qualunque rete neurale,
quindi, un sistema TTS deve stabilire *quali parole* corrispondono a ciò che è
scritto.

`````{tab} Elementare

Se al telefono devi comunicare il numero «1901», non puoi mostrarlo: devi dirlo
a parole, «millenovecentouno». La **normalizzazione** è questo stesso lavoro,
svolto da un programma.

Ad esempio, la frase «Il dott. Rossi arriva l’1/3 alle 9:30» deve diventare «il
dottor Rossi arriva il primo marzo alle nove e trenta». Il programma deve
riconoscere che «dott.» è l'abbreviazione di «dottore» (anzi di «dottor»,
davanti a un nome), che «1/3» è una data e non una frazione e che «9:30» è un
orario. Il compito sembra banale, finché non si incontrano le ambiguità: «1901»
si legge «millenovecentouno» se è un anno, ma «uno nove zero uno» se è un
interno telefonico.

Ci sono casi più difficili. La parola «ancora» si pronuncia *àncora* se indica
l'attrezzo della nave e *ancóra* se significa «di nuovo»: sulla pagina le due
parole sono identiche, e per scegliere la pronuncia bisogna capire che funzione
grammaticale ha la parola nella frase. È lo stesso problema di analisi
grammaticale affrontato in
{doc}`POS tagging ed entità </NaturalLanguageProcessing/etichettare-sequenze>`.

Un errore in questa fase passa inosservato. Se il programma legge «1901» come
«millenovecentodieci», chi ascolta sente un anno plausibile, pronunciato bene,
e senza il testo scritto davanti non può accorgersi che l'anno era un altro.
[Un errore che nessuno può correggere è più grave di uno che si sente
subito]{.pt-matita}, e per questo la normalizzazione si scrive ancora a mano,
regola per regola, invece di affidarla a una rete.

`````

`````{tab} Superiore

Formalmente, la normalizzazione è una trasduzione testo→testo che porta le
espressioni delle **classi semiotiche** (*semiotic classes*: cardinali,
ordinali, date, orari, valute, unità di misura, sigle) nella loro forma
pronunciabile. Tradizionalmente si realizza con regole e trasduttori a stati
finiti pesati (WFST), che restano lo standard nei sistemi di produzione. Gli
approcci neurali seq2seq, invece, sbagliano poco in media, ma commettono errori
gravi proprio nei casi che contano.

Sproat e Jaitly lo misurano su un grande corpus allineato. L'accuratezza
complessiva è alta, ma gli errori residui, che gli autori stessi chiamano
«sciocchi», si concentrano nelle classi semiotiche: una cifra cambiata in una
data, un orario letto come un altro. Il risultato è un testo scorrevole che
dice un'altra cosa, e chi ascolta non ha modo di accorgersi dell'errore
{cite}`sproat2016rnn`.

Il rimedio che propongono è ibrido: la rete formula le proposte, e un filtro a
stati finiti scritto a mano, che elenca le letture ammissibili di una classe,
scarta quelle impossibili (gli autori lo scrivono per le misure e le valute).
Esteso agli anni, un filtro di questo tipo lascerebbe leggere «1901» come un
anno o come un numero di interno, ma mai come *millenovecentodieci*.

Il secondo problema riguarda gli **omografi eterofoni**, cioè parole scritte
allo stesso modo ma pronunciate in modo diverso: *àncora/ancóra*,
*sùbito/subìto*, *lèggere/leggère*. Poiché la grafia non basta a distinguerli,
serve la categoria grammaticale, ottenuta con il {doc}`POS
tagging </NaturalLanguageProcessing/etichettare-sequenze>`, oppure un contesto
più ampio. La normalizzazione è la parte meno vistosa della catena e una delle
più costose da mettere a punto, e [i suoi errori, a differenza di quelli della
rete acustica, passano inosservati]{.pt-matita}.
`````

## Dal grafema al fonema

Qui tornano al centro i fonemi, perché la sintesi deve passare dalle lettere
scritte, i *grafemi*, ai suoni, e lettere e suoni non si corrispondono uno a
uno.

`````{tab} Elementare

«Pane» e «cane» differiscono soltanto per il suono iniziale, e questo basta a
farne due parole diverse. Un suono minimo che, se cambia, cambia il significato
della parola si chiama fonema.

Con la tua bocca puoi sentire anche il caso opposto, cioè suoni diversi che non
cambiano la parola; lo stesso esperimento mostra la coarticolazione descritta in
{doc}`Speech Recognition </SpeechRecognition/overview>`. Pronuncia «un cane» e
poi «un pane»: la «n» non è la stessa (nel secondo caso le labbra si chiudono
già per la «p» che segue), eppure «un» resta la stessa parola. Sono due modi di
pronunciare lo stesso fonema, e a scegliere quale usare è il suono che viene
dopo.

Le lettere, inoltre, non bastano a rappresentare i fonemi: la «c» di *casa* e
la «c» di *ciao* sono la stessa lettera, ma corrispondono a due suoni
completamente diversi. Per scrivere i suoni senza ambiguità i linguisti usano
l’**alfabeto fonetico internazionale** (IPA), in cui ogni simbolo indica un
suono e uno solo e si scrive fra due barrette: /k/ per la c di *casa*, /tʃ/ per
la c di *ciao*. Il passaggio automatico dalle lettere ai suoni si indica con la
sigla **G2P**, dall'inglese *grapheme-to-phoneme*, cioè «dal grafema al
fonema».

In questo senso l'italiano è una lingua quasi «trasparente»: con poche regole,
quasi sempre si legge come si scrive. L'inglese invece non lo è: *though*,
*tough* e *through* finiscono tutte in *-ough*, ma si pronunciano in tre modi
che non si somigliano affatto.

Anche con i fonemi giusti, però, manca ancora qualcosa. Prova a leggere ad alta
voce l'elenco della spesa e poi una battuta di teatro: in entrambi i casi le
parole si capiscono, ma cambiano la melodia della frase, le pause e la durata
delle sillabe. Questa musica della frase si chiama **prosodia**: è ciò che
distingue il recitare dal leggere, ed è la parte più difficile da insegnare a
una macchina.

`````

`````{tab} Superiore

Il fonema è l'unità sonora minima con valore distintivo: due suoni sono fonemi
diversi se esiste una **coppia minima** (*minimal pair*) che li oppone, come
/p/ e /k/ in *pane*/*cane*. Le varianti che non cambiano mai il significato si
dicono *allofoni* dello stesso fonema. La nasale di «un cane» e quella di «un
pane», l'esempio di coarticolazione di {doc}`Speech
Recognition </SpeechRecognition/overview>`, suonano diverse e non sono nemmeno
intercambiabili, perché le determina il contesto (velare davanti a velare,
bilabiale davanti a bilabiale). Scambiarle, però, altererebbe soltanto la
pronuncia, non la parola.

La conversione grafema→fonema (G2P, *grapheme-to-phoneme*) è quasi
deterministica per le ortografie trasparenti come quella italiana, dove bastano
poche regole contestuali: ⟨c⟩ → /tʃ/ davanti a ⟨e, i⟩, /k/ altrove. Restano
imprevedibili l'apertura delle vocali medie e la posizione dell'accento, che
l'ortografia non segna quasi mai. Per l'inglese, invece, la conversione è un
problema di apprendimento a tutti gli effetti, risolto spesso con un dizionario
di pronuncia affiancato da un modello seq2seq per le parole che il dizionario
non contiene.

Al di sopra dei fonemi si colloca la **prosodia**: il contorno della frequenza
fondamentale $F_0$, cioè l'intonazione, le durate dei foni e le pause. Si noti
che nei sistemi end-to-end moderni la prosodia non è annotata: il modello la
apprende implicitamente dai dati, ed è da questo apprendimento che dipende la
naturalezza della voce.

`````

## Da robot a persona: le generazioni della sintesi

La prima generazione di sintetizzatori automatizza il Voder: al posto delle
dita dell'operatrice ci sono regole scritte a mano, una per ogni suono da
produrre. Si chiama **sintesi per formanti** (*formant synthesis*), dal nome di
ciò che imita. Quando parliamo, la gola e la bocca cambiano forma e fanno
risuonare più forte alcune frequenze e non altre; è da quelle poche frequenze
rinforzate, le *formanti*, che l'orecchio distingue una «a» da una «i». La
macchina non registra nessuna voce, ma produce quelle risonanze da zero con
generatori di suono e filtri, seguendo le regole che una persona le ha scritto.
Il parlato che ne esce si capisce benissimo, non si stanca mai e non somiglia a
nessuno, se non un poco a chi ne ha scritto le regole: è la voce robotica per
eccellenza.

Le regole migliori furono scritte da Dennis Klatt, al MIT, che prese a modello
la propria voce: la misurò e inserì nelle regole le frequenze che vi aveva
trovato. La voce che ne risulta, nota come *Perfect Paul*, non è una
registrazione, perché nessun frammento della voce di Klatt finisce nella
macchina, ma le somiglia. Quelle regole, concesse in licenza, entrarono nel
DECtalk (1984), il sintetizzatore più famoso di quella generazione. Dallo stesso
lavoro di Klatt derivava anche un apparecchio di un'altra azienda, il CallText
5010 di Speech Plus, la cui voce appartiene alla stessa famiglia. Fu
quest'ultimo a entrare nella storia, perché era il sintetizzatore di Stephen
Hawking.

Hawking era il fisico più famoso del mondo, e una malattia degenerativa dei
nervi gli aveva tolto prima l'uso delle gambe, poi quello delle mani e infine
la voce. Dalla metà degli anni Ottanta parlò attraverso quella macchina:
sceglieva le parole una a una su uno schermo, azionando un interruttore con i
muscoli che riusciva ancora a muovere, e il sintetizzatore le leggeva ad alta
voce. Negli anni successivi arrivarono voci molto migliori, ma Hawking rifiutò
sempre di cambiare voce: «La tengo perché non ho ancora sentito una voce che mi
piaccia di più, e perché ormai mi ci identifico». Quel timbro metallico era
diventato *la sua* voce.

Un gruppo di tecnici lavorò per anni a emulare l'elettronica di quel
sintetizzatore, ormai introvabile. Il 26 gennaio 2018, meno di sette settimane
prima della morte di Hawking, gli portarono a casa l'emulatore, installato su
un Raspberry Pi (un computer grande come un mazzo di carte), e lo montarono
sulla sua carrozzina. Hawking scrisse: «I love it». Klatt, l'uomo che gli aveva
prestato la voce, era morto trent'anni prima, dopo che un tumore alla tiroide
gli aveva tolto la propria.

La seconda generazione, dominante dagli anni Novanta, è la **sintesi
concatenativa** (*concatenative synthesis*). Si registrano ore di parlato di
uno speaker professionista, si suddividono in frammenti e si uniscono quelli
adatti a comporre la frase richiesta; nella variante detta *unit selection*,
fra i molti frammenti disponibili si sceglie la sequenza che si raccorda
meglio. Sulle frasi facili la voce suona naturale, perché è vera voce umana, ma
le giunture si sentono e il sistema è rigido: per cambiare stile, o anche
soltanto per correggere un'intonazione, bisogna tornare in studio di
registrazione.

Fra la seconda e la terza generazione ce n'è una spesso dimenticata, che per
quindici anni ha convissuto con la concatenativa: la **sintesi parametrica
statistica** (*statistical parametric speech synthesis*). Un modello impara
dalle registrazioni la distribuzione dei parametri acustici di ciascun fonema
nel suo contesto: la forma dello spettro, che determina timbro e vocale,
l'altezza della voce $F_0$ e le durate. Un vocoder basato su regole rende poi
udibili quei parametri. A stimarli sono dapprima i modelli di Markov nascosti,
gli stessi HMM del riconoscimento classico {cite}`zen2009statistical`, e dal
2013 le reti neurali profonde {cite}`zen2013statistical`.

Rispetto alla concatenativa la sua voce suonava più liscia ma anche più
ovattata; in compenso si poteva ritoccare cambiando un numero, senza tornare in
studio. Nei test d'ascolto con cui la valutano gli autori di Tacotron 2 (voti
medi da 1 a 5, il cosiddetto MOS), la sintesi parametrica ottiene $3{,}49$,
contro il $4{,}17$ della concatenativa.

Le reti neurali entrano nella sintesi proprio attraverso la parametrica; la
generazione che le mette al centro comincia nel 2016 con WaveNet
{cite}`oord2016wavenet`, che genera l'onda sonora un campione alla volta,
sedicimila al secondo, con una sola rete e una qualità fino ad allora
irraggiungibile. WaveNet era però lentissima, e per leggere un testo aveva
bisogno che altri componenti le preparassero i fonemi, le durate e
l'intonazione. Nel giro di due anni si arriva alla forma a due stadi che è
ancora quella di oggi, e a togliere la lentezza sono i vocoder che generano
tutti i campioni insieme.

## Il TTS neurale, in due stadi

Delle quattro tappe della {numref}`fig-tts-pipeline`, le prime due, cioè la
normalizzazione del testo e la conversione in fonemi, sono una preparazione; le
ultime due sono svolte dalle due reti neurali vere e proprie, e si chiamano
stadi. Il primo stadio riceve il testo, già normalizzato e convertito in
fonemi, e ne produce il mel-spettrogramma. Il secondo riceve quell'immagine e
ne genera l'onda che esce dall'altoparlante. [I due compiti sono così diversi
che quasi sempre li svolgono due reti separate, addestrate
indipendentemente]{.pt-matita}.

### Primo stadio: dal testo al mel-spettrogramma

Il modello di riferimento è **Tacotron 2** {cite}`shen2018natural`, sviluppato
da Google, e la sua architettura è già nota: è quella del traduttore automatico
del {doc}`capitolo sul linguaggio
naturale </NaturalLanguageProcessing/overview>` e dei riconoscitori con
attenzione. Una parte della rete legge l'ingresso e un'altra scrive l'uscita,
mentre l'attenzione si sposta sul punto giusto dell'ingresso. In termini
tecnici è un encoder-decoder con attenzione, e rispetto a quei modelli cambia
soltanto che cosa produce in uscita.

`````{tab} Elementare

Tacotron 2 è lo stesso interprete che, nei riconoscitori con attenzione,
traduce a discorso finito, ma lavora nella direzione opposta: legge tutta la
frase scritta, poi la ridice, e a ogni passo la sua attenzione torna sul punto
giusto del testo di partenza. Invece di
parole, però, scrive *colonne di mel-spettrogramma*, un fotogramma sonoro alla
volta, e la sua attenzione scorre sul testo come il dito di chi impara a
leggere segue la riga. Se una vocale va tenuta a lungo, ad esempio,
l'attenzione resta ferma su quella vocale per più colonne.

Il risultato si avvicina molto a una registrazione, ma nel confronto diretto è
ancora inferiore: chi ascolta le due versioni della stessa frase preferisce
quella registrata, perché ogni tanto il modello sbaglia una pronuncia.

Il metodo ha anche il difetto tipico di chi procede una colonna alla volta
seguendo il testo con il dito: ogni tanto il dito scivola, e il modello salta
una parola o balbetta, ripetendo due volte una sillaba. È lo stesso difetto dei
riconoscitori con attenzione, nella direzione opposta.

**FastSpeech 2** {cite}`ren2021fastspeech` procede nell'ordine inverso: prima
decide *quanto dura* ogni suono, poi riempie tutte le colonne in un colpo solo,
in parallelo.

Come fa il modello a sapere quanto dura ogni suono? Glielo hanno insegnato:
prima dell'addestramento, un altro programma esamina tutte le registrazioni e
segna dove comincia e dove finisce ogni suono, così il modello ha degli esempi
da cui imparare. Quel programma è un sistema della generazione precedente, uno
di quelli su cui il riconoscimento vocale si è basato per trent'anni. [Il
metodo nuovo si appoggia quindi al vecchio per la parte che non sa fare da
solo]{.pt-matita}; i modelli della famiglia VITS hanno poi imparato a ricavare
da sé anche i confini dei suoni.

Il risultato è una sintesi decine di volte più veloce (quasi cinquanta, nelle
misure degli autori) e senza balbuzie. In cambio, la melodia della frase va
decisa in anticipo, invece di formarsi man mano che il modello procede. Per
questo FastSpeech 2 contiene anche un componente che stima l'intonazione e uno
che stima il volume, colonna per colonna. È la scelta tipica quando la voce
deve rispondere all'istante.

`````

`````{tab} Superiore

Tacotron 2 è un modello seq2seq autoregressivo. Un encoder (convoluzioni +
BiLSTM) trasforma la sequenza di caratteri o fonemi $c = (c_1, \dots, c_n)$
negli stati $\mathbf{h}_1, \dots, \mathbf{h}_n$; un decoder genera poi il
mel-spettrogramma $\mathbf{M} = (\mathbf{m}_1, \dots, \mathbf{m}_T)$, con
$\mathbf{m}_t \in \mathbb{R}^{80}$ (80 bande mel), una colonna alla volta:

$$
\mathbf{m}_t = f_\theta(\mathbf{m}_1, \dots, \mathbf{m}_{t-1}, c),
$$

dove il testo in ingresso è indicato con $c$ e non con $\mathbf{x}$ perché in
questo capitolo $\mathbf{x}$ indica già il vettore acustico di un frame: qui la
direzione è opposta, e all'ingresso c'è il testo.

Come regressore la rete è autoregressiva ma non probabilistica: non c'è una
densità da massimizzare, e la loss è la somma degli errori quadratici sui frame
mel prima e dopo la *post-net*, cinque convoluzioni che aggiungono un residuo
alla predizione. C'è poi un predittore di stop, una sigmoide che termina la
frase al primo frame in cui supera $0{,}5$.

La rete, però, non è deterministica: il dropout con probabilità $0{,}5$ sugli
strati della *pre-net* resta attivo anche in inferenza, ed è questa la sorgente
della variazione fra due letture della stessa frase {cite}`shen2018natural`.

Ogni passo del decoder è condizionato da un vettore di contesto, calcolato con
l'attenzione di Bahdanau vista a proposito della traduzione, nella variante
*location-sensitive*, che tiene traccia delle posizioni del testo su cui si è
già concentrata per favorire un avanzamento monotono.

Nei test d'ascolto degli autori il sistema completo ottiene un voto medio che,
tenuto conto dell'intervallo di confidenza, non si distingue da quello del
parlato registrato da professionisti. Nel confronto diretto sulla stessa frase,
però, gli ascoltatori preferiscono ancora la registrazione, in modo
statisticamente significativo, e nei loro commenti indicano come causa
principale qualche pronuncia sbagliata del sistema. Le due misure non si
contraddicono: indicano che la media dei voti è uno strumento meno fine del
confronto appaiato.

FastSpeech 2 elimina l'autoregressione con un *variance adaptor* a tre rami:
durate, pitch ed energia. Il predittore di durate stima quanti frame occupa
ciascun fonema, e il *length regulator* replica di conseguenza gli stati
dell'encoder ($T = \sum_i d_i$, dove $d_i$ è il numero di frame assegnati al
fonema $i$-esimo); gli altri due rami stimano pitch ed energia per ogni frame.
Il mel-spettrogramma si genera poi in parallelo.

Poiché non c'è un'attenzione da far convergere, spariscono salti e ripetizioni,
e la sintesi dell'onda, vocoder compreso, diventa $47{,}8$ volte più veloce di
quella del Transformer TTS autoregressivo con cui gli autori la confrontano. Il
confronto usa il fattore di tempo reale, cioè i secondi di calcolo per secondo
di audio: $1{,}95 \cdot 10^{-2}$ contro $9{,}32 \cdot 10^{-1}$, sulla stessa GPU
e con lo stesso vocoder {cite}`ren2021fastspeech`.

[Eliminare l'attenzione, tuttavia, sposta un problema invece di
risolverlo]{.pt-matita}. Il predittore di durate è addestrato in modo
supervisionato, e richiede quindi le durate vere di ogni fonema; un corpus TTS,
però, è fatto di coppie testo-audio, non di segmentazioni fonema per fonema.
Ricavare queste segmentazioni a mano è impraticabile, come si è visto dal lato
del riconoscimento.

Il predittore riceve le durate da un **allineatore forzato** (*forced aligner*)
esterno, applicato ai dati prima dell'addestramento: nell'articolo è il
Montreal Forced Aligner, costruito sopra un sistema HMM della generazione
precedente. L'allineamento, in definitiva, non sparisce: esce dal modello e
diventa un passo di preparazione dei dati, affidato proprio a un sistema della
generazione che il modello dovrebbe superare.

La scelta è deliberata: gli autori adottano l'allineatore esterno *al posto*
del maestro autoregressivo di FastSpeech 1 per avere allineamenti più accurati.
Sanno però che la dipendenza da un allineatore esterno resta un limite, e in
una nota della stessa pagina scrivono che lavoreranno a una sintesi non
autoregressiva senza modelli di allineamento esterni.

VITS {cite}`kim2021vits` supera questo limite fondendo i due stadi in un unico
modello generativo. È un autoencoder variazionale condizionato dal testo (la
famiglia del {doc}`capitolo sui modelli latenti </ModelliLatenti/overview>`),
in cui un *normalizing flow* dà forma alla distribuzione a priori e un
generatore del tipo di HiFi-GAN fa da decoder. Il modello è addestrato con
l'ELBO più le perdite avversarie. L'allineamento fra fonemi e frame si stima
durante l'addestramento, con una ricerca dell'allineamento monotono più
probabile (*Monotonic Alignment Search*), e un predittore di durate stocastico
dà a ogni lettura un ritmo un po’ diverso. Nella prova degli autori, su
LJSpeech, VITS ottiene $4{,}43$ di MOS contro il $4{,}46$ del parlato
registrato.

`````

### Secondo stadio: il vocoder

Il **vocoder** è il modello che riceve il mel-spettrogramma e ne genera l'onda
vera e propria, quella che si può ascoltare.

Il nome riporta al Voder: *vocoder* sta per *voice coder*, e ai Bell Labs
indicava la macchina con cui Homer Dudley compiva due operazioni opposte. Prima
scomponeva una voce in poche misure essenziali, che sul cavo del telefono
occupano molto meno spazio della voce intera e quindi costano meno da
trasmettere; poi, all'altro capo della linea, ricostruiva una voce a partire da
quelle misure. Il Voder era la metà del vocoder che ricostruisce la voce,
presentata all'Esposizione universale con una tastiera al posto del cavo.

`````{tab} Elementare

Il mel-spettrogramma è il progetto della casa, e il vocoder è l'impresa che la
costruisce mattone su mattone. WaveNet, che hai già incontrato in
{doc}`Generare suono e musica </Audio/generazione-audio>` quando generava
musica, lavora come un amanuense: scrive l'onda un campione alla volta,
sedicimila al secondo, e decide ogni campione in base a quelli che ha già
scritto. La qualità è altissima, ma la lentezza è proverbiale: nella versione a
ventiquattromila campioni al secondo, con le schede grafiche di allora, un
secondo di parlato richiedeva più di due minuti di calcolo.

**HiFi-GAN** risolve il problema con una gara fra un falsario e alcuni esperti
d'arte. È l'idea delle GAN, le reti avversarie generative, a cui è dedicato un
{doc}`capitolo intero </GAN/overview>`. Una rete, il falsario, impara a
produrre l'onda intera in un colpo solo, mentre altre reti, gli esperti,
cercano di distinguere l'audio vero da quello fabbricato.

Gli esperti sono parecchi, perché uno solo sarebbe facile da ingannare. Alcuni
esaminano l'onda in tutto il suo dettaglio, altri la sentono sfocata, a grana
più grossa, e altri ancora la ascoltano a intervalli regolari, per cogliere le
ripetizioni che stanno alla base di una vocale. Un difetto che sfugge all'uno
salta all'orecchio dell'altro, e quindi il falsario deve ingannarli tutti.

C'è poi un controllo in più: dall'onda appena fabbricata si ricostruisce
l'immagine a bande e la si confronta con quella di partenza. In questo modo il
falsario non può limitarsi a produrre una voce bellissima che pronuncia
un'altra frase. Falsario ed esperti si allenano a vicenda, finché il falso non
si distingue più dal vero.

Il risultato è [una qualità paragonabile a quella di WaveNet, con una
generazione molto più veloce del tempo reale]{.pt-matita}: per fabbricare un
secondo di parlato HiFi-GAN impiega molto meno di un secondo, tanto che in un
secondo di calcolo ne produce minuti. Il calcolo si svolge su una scheda
grafica, che qui non disegna niente ma esegue migliaia di moltiplicazioni
contemporaneamente.

`````

`````{tab} Superiore

WaveNet {cite}`oord2016wavenet` è la stessa rete di {doc}`Generare suono e
musica </Audio/generazione-audio>`. Qui compare condizionata al
mel-spettrogramma, e i campioni sono indicati con $a$ perché in questo capitolo
$\mathbf{x}$ è già il vettore acustico di un frame. La rete modella l'onda in
modo autoregressivo:

$$
p(\mathbf{a} \mid \mathbf{M}) =
\prod_{t=1}^{T'} p(a_t \mid a_1, \dots, a_{t-1}, \mathbf{M}),
$$

dove $\mathbf{a}$ è l'onda intera, $a_t$ il campione audio al passo $t$, $T'$
il numero di campioni dell'onda e $\mathbf{M}$ il mel-spettrogramma che
condiziona la generazione. Questo numero di campioni non va confuso con il $T$
delle colonne del mel-spettrogramma, perché i campioni sono centinaia di volte
più numerosi delle colonne. Nella versione originale ogni campione è
quantizzato su 256 livelli con compansione $\mu$-law; il vocoder di Tacotron 2
{cite}`shen2018natural` sostituisce la softmax sui 256 livelli con una mistura
di dieci distribuzioni logistiche su campioni a 16 bit, come Parallel WaveNet
{cite}`oord2018parallel`.

L'architettura usa convoluzioni causali dilatate, con una dilatazione che
raddoppia a ogni strato fino a un valore massimo e poi riparte da uno.
All'interno di un ciclo il campo recettivo cresce quindi in modo esponenziale,
e impilando più cicli lo si porta a un paio di centinaia di millisecondi. Il
limite è strutturale: la generazione richiede $T'$ passi sequenziali, cioè
ventiquattromila per ogni secondo di audio alla frequenza di campionamento
dell'articolo di Tacotron 2 (24 kHz; il corpus pubblico LJSpeech è a 22.050
Hz). Su una GPU P100 la WaveNet autoregressiva genera $172$ campioni al
secondo, cioè impiega circa centoquaranta secondi di calcolo per un secondo di
voce {cite}`oord2018parallel`.

HiFi-GAN {cite}`kong2020hifi` sostituisce l'autoregressione con il gioco
avversario del capitolo sulle GAN, con una differenza nella funzione di
perdita: al posto dell'entropia incrociata binaria della GAN originale usa i
minimi quadrati (LSGAN), che impediscono ai gradienti di annullarsi. Il
generatore è una pila di convoluzioni trasposte che sovracampiona il
mel-spettrogramma fino alla frequenza dell'onda. I discriminatori appartengono
a due famiglie: i *multi-period*, che riorganizzano l'onda secondo periodi
diversi per coglierne le periodicità, e i *multi-scale*, che la analizzano a
risoluzioni diverse. Alla loss avversaria si sommano una *feature matching
loss* e una loss L1 fra i mel-spettrogrammi dell'audio vero e di quello
generato, che stabilizzano l'addestramento.

In definitiva, [la differenza di costo è strutturale: WaveNet esegue $T'$
passi sequenziali, HiFi-GAN uno solo]{.pt-matita}. Su una singola GPU la
velocità misurata dagli autori supera di due ordini di grandezza il tempo
reale, con una naturalezza percepita pari a quella dei vocoder autoregressivi.

`````

## Quanto è naturale? L'orecchio come giudice

Per il riconoscimento avevamo una misura di qualità, il WER, cioè il tasso di
errore sulle parole: si confronta la trascrizione con quella corretta e si
contano le correzioni necessarie. Per la sintesi, invece, una «trascrizione
corretta» non esiste, perché la stessa frase si può pronunciare bene in mille
modi diversi e nessuno di questi modi è più vero degli altri.

`````{tab} Elementare

Per giudicare un doppiatore lo si ascolta, e la sintesi si giudica allo stesso
modo. Il **MOS** (*mean opinion score*, punteggio medio di opinione) funziona
così: si fa ascoltare la stessa frase a un gruppo di persone, si chiede a
ciascuna un voto da 1 («pessima») a 5 («eccellente») e si calcola la media dei
voti.

[Un voto isolato, però, non dice niente]{.pt-matita}. Per interpretarlo serve
un termine di paragone, cioè il voto ottenuto, nella stessa prova, da alcune
registrazioni di voce umana vera, inserite fra le altre senza dirlo agli
ascoltatori. Ad esempio, se il sistema prende 4,2 e le registrazioni, nella
stessa prova, 4,5, la voce sintetica sta tre decimi sotto quella vera. Se
invece le registrazioni prendono 3,9, lo stesso 4,2 significa che la voce
sintetica è piaciuta più di quella vera.

Il paragone deve stare dentro la stessa prova perché il voto dipende da chi
ascolta e da come ascolta: trenta persone in una stanza con le cuffie giudicano
in un modo, trenta persone a casa propria in un altro. Lo stesso sistema può
quindi prendere 4,5 in uno studio e 3,7 in un altro senza essere cambiato in
alcun modo. Per la stessa ragione, confrontare il MOS di un articolo con quello
di un altro non dice nulla: è come confrontare i voti di due professori diversi.

Una variazione simile, più piccola, si osserva anche all'interno di una sola
prova: se cambia il gruppo di ascoltatori, i voti si spostano di qualche
centesimo. Di conseguenza, una differenza di tre decimi indica un divario reale,
mentre una differenza di tre centesimi è soltanto rumore.

L'alternativa più affidabile è il test A/B: si fanno ascoltare due versioni
della stessa frase e si chiede «quale preferisci?». Scegliere fra due versioni
è più facile che dare un voto in assoluto, e permette di cogliere differenze
più piccole.

Un'altra verifica è molto semplice: si fa trascrivere la voce sintetica da un
riconoscitore e si controlla se la trascrizione coincide con il testo di
partenza. Questa verifica non dice se la voce è bella, ma scopre subito i
sistemi che saltano o ripetono le parole. Nessuna formula, comunque, può
sostituire l'orecchio: la naturalezza è un giudizio umano, e due onde
matematicamente diversissime possono suonare entrambe perfette.

`````

`````{tab} Superiore

Il **MOS** è la media dei giudizi su una scala da 1 a 5, $\mathrm{MOS} =
\frac{1}{N}\sum_{i=1}^{N} s_i$, dove $s_i$ è il voto dell'ascoltatore $i$-esimo
e $N$ è il numero di ascoltatori (e non il numero di parole del riferimento,
come nel WER). Si riporta con l'intervallo di confidenza al 95% e richiede un
protocollo rigoroso: frasi escluse dall'addestramento, ascoltatori madrelingua,
cuffie, campioni mescolati con parlato reale che fa da ancoraggio. Le
alternative sono i test di preferenza A/B e quelli di discriminazione ABX, in
cui si chiede a quale di due campioni corrisponde un terzo.

Il MOS ha due debolezze strutturali. La prima è che [il MOS è relativo al
gruppo di ascoltatori e alle condizioni della prova, quindi i numeri di studi
diversi non sono confrontabili]{.pt-matita}. Ad esempio, nell'articolo di
Tacotron 2 il *parlato umano registrato* ottiene $4{,}58$, mentre in quello di
FastSpeech 2, tre anni dopo, ottiene $4{,}30$. Sono ventotto centesimi di
differenza fra due righe che portano la stessa etichetta, ma dietro le quali ci
sono esperimenti del tutto diversi: una professionista registrata in studio
contro il corpus pubblico LJSpeech, altri ascoltatori, un altro protocollo.
Usare lo stesso corpus non risolve il problema: il parlato registrato di
LJSpeech, che ottiene $4{,}30$ in FastSpeech 2, prende $4{,}46$ nell'articolo di
VITS {cite}`kim2021vits`.

La seconda debolezza riguarda i numeri di una stessa tabella: nemmeno questi si
leggono per differenza se i loro intervalli di confidenza si sovrappongono,
come accade fra Tacotron 2 e il parlato registrato. Le metriche oggettive,
d'altra parte, come la distorsione mel-cepstrale dal riferimento, correlano
male con la qualità percepita: il TTS è un problema *uno-a-molti*, e quelle
metriche penalizzano pronunce legittime solo perché diverse dal riferimento.

Per distinguere due sistemi di qualità vicina si usa il confronto appaiato. Il
CMOS (*comparative MOS*) chiede agli ascoltatori un voto da $-3$ a $+3$ sulla
stessa frase prodotta dai due sistemi; è la misura con cui gli autori di
FastSpeech 2 valutano le proprie scelte di progetto e quelli di VALL-E
confrontano il loro sistema con gli altri.

Anche un riconoscitore è utile in questo contesto: si trascrive il parlato
sintetico e si calcola il WER rispetto al testo di partenza. Questa misura
riguarda l'intelligibilità e non la naturalezza, ma individua i sistemi che
saltano o ripetono parole. Gli autori di VALL-E la calcolano usando come
riconoscitore un HuBERT-Large rifinito con una testa CTC, senza modello di
linguaggio, e la affiancano a una misura di somiglianza del parlante calcolata
da un modello di verifica {cite}`wang2023neural`. La naturalezza, tuttavia,
resta affidata all'orecchio umano.

`````

## La voce di chi? Cloni, truffe e consenso

La sintesi vocale ha anche un rovescio: gli stessi modelli, addestrati sulla
voce di una persona specifica, producono un **clone vocale**. La quantità di
registrazioni necessaria è crollata da ore a secondi da quando, per imitare una
voce nuova, il modello non si riaddestra più, ma si *condiziona*. Un secondo
modello, addestrato a riconoscere chi parla, ricava da un campione di pochi
secondi un vettore che descrive il timbro di quella voce, e il sintetizzatore
riceve questo vettore come riceve il testo {cite}`jia2018transfer`.

Il passo successivo segue la strada dei token descritta in {doc}`Generare suono
e musica </Audio/generazione-audio>`. VALL-E {cite}`wang2023neural` tratta la
sintesi come un modello di linguaggio che, invece di parole, scrive i token di
un codec neurale, EnCodec, quello di {doc}`Codec neurali
</Audio/codec-neurali>`. Riceve i fonemi del testo e tre secondi di una voce mai
sentita, già convertiti in token, e prosegue la sequenza nella stessa voce, con
lo stesso ambiente acustico e la stessa emozione: è la continuazione di
AudioLM, guidata da un testo.

Nel codec ogni istante è rappresentato da una pila di otto token. Un
Transformer autoregressivo scrive il primo livello, un istante dopo l'altro; un
secondo Transformer scrive gli altri sette, un livello alla volta ma su tutti
gli istanti in parallelo.

VALL-E è addestrato su sessantamila ore di audiolibri inglesi, e presenta due
difetti già incontrati. Il primo riguarda i fonemi di quelle registrazioni:
nessuno li ha trascritti a mano, e a ricavarli dall'audio è stato un
riconoscitore della vecchia catena, un DNN-HMM, con i suoi errori. Il secondo è
comune a ogni modello che produce l'uscita rileggendo ciò che ha già scritto: a
volte salta o ripete una parola, come dichiarano gli stessi autori.

Le truffe con voci clonate sono già avvenute. Nel 2019 il *Wall Street Journal*
raccontò il caso dell'amministratore delegato di un'azienda energetica
britannica che riceve una telefonata: dall'altra parte c'è la voce del capo
della casa madre tedesca, che gli chiede di pagare con urgenza un fornitore
ungherese. L'amministratore riconosce la voce e trasferisce 220.000 euro, ma
quella voce era fabbricata. Da allora lo schema si è ripetuto in casi di ogni
entità, fino alle telefonate che imitano la voce di un familiare in difficoltà.

La questione di fondo è il consenso. La voce identifica una persona: quando la
si elabora per riconoscere chi parla, la legge europea sulla protezione dei
dati la classifica fra i dati biometrici, come un volto o un'impronta digitale.
La voce, inoltre, fa parte dell'identità di una persona, e Hawking, che per
trent'anni rifiutò voci «migliori» della sua, lo sapeva bene. [Clonare una voce
senza permesso significa far parlare qualcuno senza che lo abbia
deciso]{.pt-matita}.

Una contromisura tecnica è il **watermarking**, una filigrana inudibile
inserita nell'onda sintetica per poterla riconoscere in seguito, come il filo
di sicurezza di una banconota. La filigrana funziona però soltanto sulle voci
generate da chi la applica, e chi vuole può tentare di rimuoverla. Per questo
la difesa più efficace è anche la più antica, e non è tecnica: se una voce
chiede con urgenza denaro o dati, si riattacca e si richiama il numero che si
conosce. Serve anche una parola d'ordine concordata in famiglia, che non costa
nulla e non si può clonare.

La stessa tecnologia, d'altra parte, può restituire la voce a chi la sta
perdendo a causa di una malattia neurodegenerativa, purché la si registri prima
che scompaia.

## In pratica: sintetizzare una frase

Per ascoltare una voce sintetica non serve molto: la libreria `torchaudio`
mette a disposizione i due stadi già addestrati, e per collegarli bastano una
decina di righe. Nell'esempio Tacotron 2 produce il mel-spettrogramma, e un
vocoder chiamato WaveRNN lo trasforma in onda. WaveRNN è un modello più leggero
della stessa famiglia di WaveNet, e come WaveNet genera un campione alla volta.
La frase da pronunciare è la traduzione inglese di «il gatto nero salta sul
muro», che ci accompagna dal {doc}`capitolo sul linguaggio
naturale </NaturalLanguageProcessing/overview>`.

```python
import torch
import torchaudio
import soundfile as sf

# bundle preaddestrato: Tacotron 2 (da caratteri) + vocoder WaveRNN,
# voce inglese femminile (registrazioni LJSpeech)
bundle = torchaudio.pipelines.TACOTRON2_WAVERNN_CHAR_LJSPEECH

processor = bundle.get_text_processor()   # testo -> ID dei caratteri
tacotron2 = bundle.get_tacotron2()        # caratteri -> mel-spettrogramma
vocoder = bundle.get_vocoder()            # mel-spettrogramma -> onda

testo = "The black cat jumps on the wall."

# inference_mode: stiamo solo usando i modelli, non addestrandoli,
# quindi PyTorch può risparmiare memoria e tempo
with torch.inference_mode():
    token, lunghezze = processor(testo)
    mel, mel_len, _ = tacotron2.infer(token, lunghezze)   # il primo stadio
    onda, onda_len = vocoder(mel, mel_len)                # il secondo

# onda contiene un gruppo di frasi: qui ce n'è una sola, ed è la prima
sf.write("gatto.wav", onda[0].cpu().numpy(), vocoder.sample_rate)
print(onda.shape, vocoder.sample_rate)  # es. torch.Size([1, ...]) e 22050
```

:::{only} html
In `gatto.wav` ci sono un paio di secondi di voce sintetica, e vanno
ascoltati: nessuna descrizione scritta dice quello che dicono.
:::

Un **bundle** è un pacchetto già pronto, che contiene i due modelli e i numeri
che hanno imparato, cioè i pesi, scaricati insieme. I pesi sono stati
addestrati su una voce inglese, quindi una frase italiana verrà letta con un
buffo accento anglofono.

L'ultimo numero stampato dal programma, 22.050, è la frequenza di
campionamento della voce su cui il modello è stato addestrato. Le frequenze
incontrate finora sono tre: 16.000 Hz per il riconoscimento (e per Whisper),
24.000 Hz per Tacotron 2 nell'articolo che lo presenta e 22.050 Hz per le
registrazioni LJSpeech di questo modello. Sono scelte di progetto: più campioni
al secondo permettono di rappresentare suoni più acuti, ma producono anche più
dati da elaborare. Le frequenze non vanno mescolate, perché un modello
addestrato a una frequenza va usato a quella stessa frequenza.

Per l'italiano esistono modelli aperti, cioè scaricabili e utilizzabili da
chiunque, pesi compresi, addestrati su registrazioni in lingua italiana. Fra
questi ci sono in particolare i modelli della famiglia **VITS**
{cite}`kim2021vits`, che fondono i due stadi in una sola rete, addestrata tutta
insieme dal testo all'onda, e stimano al proprio interno dove comincia e dove
finisce ogni suono.

Riconoscimento e sintesi, collegati da un modello che decide che cosa
rispondere, formano lo scheletro di un assistente vocale: la catena che si
attiva quando chiedi al telefono «che ore sono?» e termina con una voce
sintetica che ti risponde.



`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La sintesi vocale percorre al contrario la strada del riconoscimento: nel
  testo si sciolgono numeri e sigle, si scrivono i suoni, si disegna l'immagine
  a bande e infine si costruisce l'onda. L'immagine a bande (il
  mel-spettrogramma) è il punto d'incontro dei due viaggi, ma le due parti la
  calcolano con finestre diverse, e quella prodotta da un sintetizzatore non va
  data a un riconoscitore.
- Il modello acustico svolge nei due viaggi lavori opposti: nel riconoscimento
  ascolta i suoni e dice quali sono, nella sintesi legge il testo e decide
  quali suoni produrre.
- Sciogliere il testo (la normalizzazione) è il lavoro meno appariscente, e i
  suoi errori si notano di meno: «1901» si legge «millenovecentouno» o «uno
  nove zero uno» a seconda di che cosa rappresenta. Poi si passa dalle lettere
  ai suoni della lingua, i fonemi, con il passaggio detto G2P: la c di *casa* e
  la c di *ciao* sono la stessa lettera, ma due fonemi diversi. Sopra i fonemi
  c'è la prosodia, la musica della frase: pause, durate, intonazione.
- Le macchine parlanti si dividono in generazioni: quella per formanti, che
  produce i suoni da zero seguendo regole ed è la voce robotica di Hawking;
  quella concatenativa, che unisce frammenti di voce vera; quella neurale, di
  oggi. In mezzo, per quindici anni, c'è stata quella parametrica, che impara
  dalle registrazioni i numeri che descrivono ogni suono.
- Oggi il lavoro è diviso in due: un modello scrive l'immagine del suono
  (Tacotron 2 una colonna alla volta, FastSpeech 2 tutte insieme e
  senza balbettare) e un secondo modello, il vocoder, la trasforma in
  onda (WaveNet un campione alla volta e lentissimo, HiFi-GAN tutto in
  un colpo e velocissimo).
- Se la qualità è buona lo decide l'orecchio: si chiede a un gruppo di persone
  di dare un voto (MOS) o di dire quale fra due versioni preferisce (test A/B).
  Un voto isolato non dice niente: va letto accanto al voto ottenuto, nella
  stessa prova, dalle registrazioni di voce vera. Nessun calcolo automatico
  basta, perché la stessa frase si può dire bene in mille modi diversi.
- Clonare una voce è facile, e le truffe lo sfruttano già. La voce fa parte
  dell'identità di una persona: il permesso di chi parla è il minimo, e al
  telefono la difesa efficace è riattaccare e richiamare il numero vero.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il TTS percorre la pipeline dell'ASR al contrario: testo →
  normalizzazione → fonemi → mel-spettrogramma → onda. Il mel-spettrogramma
  è il punto d'incontro dei due viaggi, ma non è lo stesso tensore: finestre e
  passi sono diversi dalle due parti (10 ms nell'ASR, 12,5 ms in Tacotron 2).
- La normalizzazione scioglie numeri, date e sigle («1901» →
  «millenovecentouno») e disambigua gli omografi (*àncora/ancóra*) col
  contesto; il G2P converte i grafemi in fonemi (la c di *casa* è
  /k/, quella di *ciao* è /tʃ/): facile in italiano, difficile in inglese.
  Sopra tutto c'è la prosodia: intonazione, durate, pause.
- Le generazioni: sintesi per formanti (robotica: le regole di Klatt, il
  DECtalk, e il CallText 5010 che dava la voce a Hawking), concatenativa
  (ritagli di voce vera ricuciti), neurale; in mezzo la parametrica statistica,
  con HMM e poi reti profonde a stimare i parametri acustici.
- Il TTS neurale lavora in due stadi: un modello acustico testo→mel
  (Tacotron 2, seq2seq con attenzione; FastSpeech 2, parallelo e più
  stabile, ma con le durate fornite da un allineatore forzato esterno, un
  limite che VITS supera stimando l'allineamento dentro un modello unico) e un
  vocoder mel→onda (WaveNet, autoregressivo e lento; HiFi-GAN,
  avversario e di ordini di grandezza più veloce).
- La naturalezza si misura con l'orecchio: MOS, test A/B, CMOS; nessuna
  metrica automatica è pienamente affidabile, perché la sintesi è un problema
  uno-a-molti. Il MOS non si confronta fra prove diverse, nemmeno sullo stesso
  corpus, e dentro la stessa prova due numeri con intervalli di confidenza
  sovrapposti non si leggono per differenza. Il WER del parlato sintetico,
  trascritto da un riconoscitore, ne misura l'intelligibilità.
- La clonazione vocale è già usata nelle truffe. La voce identifica chi
  parla, e trattata per riconoscerlo è un dato biometrico per la legge
  europea; il consenso è il minimo, e il watermarking riconosce soltanto le
  voci di chi lo applica.
```

`````

Quando le risposte accettabili sono molte, nessun calcolo automatico stabilisce
quale sia valida, e a giudicare se una voce sintetica è buona resta l'orecchio.
È la condizione di ogni modello che genera dati nuovi invece di riconoscerli, e
i due capitoli che seguono la affrontano da due lati diversi.

Il {doc}`capitolo sui modelli latenti </ModelliLatenti/overview>` parte da un
problema più antico, i fattori nascosti dietro dati che si somigliano. Fra i
suoi modelli ritrova la clessidra dei {doc}`codec neurali
</Audio/codec-neurali>`, l'autoencoder che stringe il suono in un pugno di
numeri: per generare un dato mai visto basta imparare a estrarre a caso un
nuovo gruppo di numeri e lasciare che il decoder lo trasformi.

Il {doc}`capitolo sulle GAN </GAN/overview>` sceglie la strada opposta e
introduce un giudice. Ne hai già visto un esempio nella gara fra generatore e
discriminatori che permette a HiFi-GAN di scrivere l'onda in un colpo solo;
quel capitolo ne analizza il meccanismo per mostrare a quali condizioni una
gara di questo tipo resta stabile.

[^stesso-tipo]: Riconoscimento e sintesi suddividono il suono in modo diverso,
    perché hanno scopi diversi. Il riconoscimento analizza finestre di
    venticinque millesimi di secondo e ne comincia una nuova ogni dieci;
    Tacotron 2, il modello di sintesi di riferimento, usa finestre di cinquanta
    millesimi e ne comincia una nuova ogni dodici e mezzo. Le immagini a bande
    che ne risultano sono costruite con finestre e passi diversi, e per questo
    quella prodotta da un sintetizzatore non va data a un riconoscitore
    addestrato sulle altre: le colonne non cadono dove il riconoscitore se le
    aspetta.

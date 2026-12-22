---
titolo_ricerca: "Apprendimento auto-supervisionato: il segnale nei dati"
descrizione: "Come si impara senza etichette: un compito la cui risposta è già
  nei dati, quanta informazione porta e come cinque pretesti seguono lo stesso
  meccanismo."
---
# Auto-supervisione: il segnale è già nei dati

```{image} ../figures/aperture/auto-supervisione.png
:class: pt-apertura only-light
:width: 100%
:alt: Una fila di tessere come le parole di una frase, con una tessera mancante che una mano sta rimettendo al suo posto.
```

```{image} ../figures/aperture/auto-supervisione-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una fila di tessere come le parole di una frase, con una tessera mancante che una mano sta rimettendo al suo posto.
```

Wilson Taylor studiava il giornalismo, non i calcolatori, e nel 1953 aveva un
problema pratico: misurare quanto un testo fosse facile da leggere. Le formule
allora in uso contavano le sillabe e la lunghezza delle frasi, e non lo
convincevano. Propose quindi un metodo diverso e molto più diretto
{cite}`taylor1953cloze`: si prende un testo, si cancellano alcune parole,
scelte a caso o a intervalli regolari, e lo si dà da completare a un gruppo di
lettori. Quante più parole i lettori indovinano, tanto più il testo è
prevedibile per loro, e quindi facile da leggere. Taylor chiamò il procedimento
*cloze*, un nome che richiama la chiusura percettiva studiata dalla psicologia
della forma, cioè la tendenza a completare una figura interrotta.

Con il suo metodo Taylor misurava i testi mettendo alla prova i lettori.
Sessantasei anni dopo lo stesso gioco, coprire una parola e farla indovinare, è
diventato il modo in cui si addestrano i modelli di linguaggio. Gli autori di
BERT lo riconoscono e rimandano a Taylor: il loro esercizio, scrivono, in
letteratura si chiama *compito cloze* {cite}`devlin2019bert`. L'esercizio è
rimasto lo stesso, ma sono cambiati chi lo svolge e lo scopo: un tempo serviva
a mettere alla prova un lettore, oggi serve a costruirne uno.

Il gioco di Taylor è già comparso in quattro campi (il linguaggio, la visione,
l'audio, la visione insieme al linguaggio), e un quinto, i modelli del mondo
(*world model*), viene subito dopo. Ogni volta si è presentato in una forma
diversa, adatta al campo e descritta con il suo lessico; oggi è alla base del
pre-addestramento dei modelli di linguaggio, di visione e di parlato più usati.
Che cosa hanno in comune questi cinque casi, e perché funzionano senza che
nessuno etichetti i dati?

## Un compito la cui risposta è già nei dati

Questo modo di imparare si chiama **apprendimento auto-supervisionato**
(*self-supervised learning*). La sezione {doc}`Imparare a vedere senza etichette
</VisioneArtificiale/senza-etichette>` ne ha già dato la definizione per le
immagini: si costruisce un compito, detto **pretesto** (*pretext task*), il cui
bersaglio, cioè la risposta giusta, si ricava dal dato con un'operazione
meccanica, senza che nessuno debba annotarlo. La soluzione del pretesto, in sé,
non interessa a nessuno; interessa la rappresentazione che il modello deve
costruirsi per riuscire a trovarla.

Rispetto all'apprendimento supervisionato, la differenza principale riguarda
chi fornisce la risposta giusta. Nell'apprendimento supervisionato la scrive una
persona, un esempio alla volta; nell'auto-supervisionato la si ricava dal dato
stesso, ed è la parola che è stata coperta, il pezzo di immagine che è stato
ritagliato o il fotogramma che viene dopo.

Per il resto, nei modelli che indovinano la parola coperta o la parola
successiva non cambia nulla: la rete è quella dell'apprendimento
supervisionato, la perdita è la stessa cross-entropia, e il bersaglio prende il
posto dell'etichetta. Nei metodi che confrontano due versioni della stessa
immagine, invece, cambiano anche la perdita e l'architettura, e di questi
metodi si occupa la sezione sulle {doc}`quattro
famiglie </AutoSupervisione/famiglie>`. In tutti i casi, però, [la risposta era
già nei dati, e nessuno ha dovuto scriverla a mano]{.pt-matita}.

Detta così, l'idea può sembrare un trucco: che cosa resta da imparare da una
risposta che si conosceva già? Per rispondere bisogna guardare quanta
informazione può portare il bersaglio.

## Quanta informazione porta una risposta

Le tre grandi forme di apprendimento, cioè l'apprendimento supervisionato,
quello per rinforzo e quello auto-supervisionato, di solito si distinguono per
come sono costruite. Si possono però confrontare anche con un altro criterio,
che guarda soltanto a quanto è grande la risposta con cui il modello si
corregge, e non a quanto sia corretta.

`````{tab} Elementare

Per imparare a riconoscere gli uccelli ci sono tre modi.

Nel primo, qualcuno ti mostra una fotografia e ti dice una parola:
«cardellino». Hai imparato qualcosa, ma per quella fotografia hai ricevuto
soltanto quella parola, scelta da un elenco di nomi che qualcuno aveva compilato
in precedenza.

Nel secondo, ti mostrano la stessa fotografia con metà dell'immagine coperta e
ti chiedono di disegnare la parte mancante. Questa volta la risposta giusta è
tutta la metà nascosta, e non più una parola sola: la forma del becco, il
colore delle ali, il ramo che prosegue, l'ombra che cade dalla parte giusta.
Per riempire quel buco devi aver capito parecchio, e ogni dettaglio che indovini
o sbagli ti dice qualcosa.

Nel terzo, passi tutta la giornata in un bosco a osservare gli uccelli, e la
sera qualcuno ti dice: «oggi hai fatto bene». Per una giornata intera hai
ricevuto una frase sola, che vale per tutto quello che hai fatto. Se la
giornata fosse durata un'ora, o una settimana, la frase sarebbe stata comunque
una. E nessuno ti dice quali, fra tutti gli sguardi che hai dato, fossero
quelli buoni.

La fotografia con il suo nome corrisponde all'apprendimento supervisionato, la
giornata nel bosco all'apprendimento per rinforzo, il buco da riempire
all'auto-supervisione. Solo in quest'ultimo caso la correzione che ricevi è
grande quanto l'immagine che stai guardando.

`````

`````{tab} Superiore

La grandezza da considerare è l'informazione portata dal **bersaglio**, cioè
dalla risposta corretta rispetto alla quale si calcola la perdita. Una scelta
fra $K$ possibilità porta *in media* al più $\log_2 K$ bit. Questo valore è
l'entropia del caso equiprobabile, che è un limite superiore per tutti gli altri
casi, e la sua derivazione si trova in {doc}`Teoria dell'informazione
</Matematica/teoria-informazione>`.

Ne seguono tre calcoli, che danno limiti superiori e non misure:

- un'etichetta su $K = 1000$ classi porta al più $\log_2 1000 \approx 10$ bit,
  e li porta una volta per immagine;
- un token su un vocabolario di $V = 128\,000$ porta al più
  $\log_2 128\,000 \approx 17$ bit, ma li porta per ogni token, e un esempio di
  pre-addestramento è una finestra di migliaia di token;
- una ricompensa binaria porta al più 1 bit, e lo porta una volta per episodio,
  cioè per l'intera traiettoria, qualunque sia la sua lunghezza.

La voce decisiva è l'ultima, e lo è per il denominatore più che per il numero
di bit. Nell'apprendimento supervisionato e in quello auto-supervisionato il
bersaglio si misura per esempio o per token, nel rinforzo per episodio, e un
episodio può durare un passo oppure diecimila.

`````


L'informazione si misura in bit, la stessa unità del gioco delle venti domande
nella {doc}`teoria dell'informazione </Matematica/teoria-informazione>`. Una
risposta scelta fra mille possibilità si indovina con dieci domande a cui si
risponde sì o no, perché ogni domanda dimezza le possibilità rimaste (mille,
cinquecento, duecentocinquanta, e così via): per questo vale in media al più
dieci bit. Un esito binario, come vinto o perso, ne vale in media al più uno.

```python
from math import log2

# Quanta informazione porta AL PIU' il bersaglio, cioe' la risposta giusta su
# cui il modello si corregge. E' un tetto: quanto ne passa davvero e' un'altra
# domanda.

def bit_per_scelta(n):
    """Una scelta fra n possibilita' equiprobabili vale log2(n) bit."""
    return log2(n)

CLASSI = 1000         # ImageNet: una foto, una categoria fra mille
VOCABOLARIO = 128000  # un tokenizzatore di oggi
FINESTRA = 8192       # token in un esempio di pre-addestramento
PASSI = 10000         # passi di una partita prima del verdetto

etichetta = bit_per_scelta(CLASSI)
token     = bit_per_scelta(VOCABOLARIO)
testo     = token * FINESTRA
rinforzo  = bit_per_scelta(2)   # vinto o perso: una risposta binaria

print(f"{'compito':34s} {'tetto in bit':>16s}")
print("-" * 51)
print(f"{'etichetta su ' + str(CLASSI) + ' classi, per foto':34s} "
      f"{etichetta:16.1f}")
print(f"{'un token su ' + str(VOCABOLARIO):34s} {token:16.1f}")
print(f"{'una finestra di ' + str(FINESTRA) + ' token':34s} {testo:16.1f}")
print(f"{'vinto o perso, a fine partita':34s} {rinforzo:16.1f}")
print()
print(f"la finestra di testo vale {testo/etichetta:,.0f} etichette".replace(",", "."))
print(f"e {testo/rinforzo:,.0f} verdetti di fine partita".replace(",", "."))
print(f"spalmato sui {PASSI} passi della partita, il verdetto")
print(f"vale {rinforzo/PASSI:.4f} bit per passo")
```

```text
compito                                tetto in bit
---------------------------------------------------
etichetta su 1000 classi, per foto             10.0
un token su 128000                             17.0
una finestra di 8192 token                 138983.7
vinto o perso, a fine partita                   1.0

la finestra di testo vale 13.946 etichette
e 138.984 verdetti di fine partita
spalmato sui 10000 passi della partita, il verdetto
vale 0.0001 bit per passo
```

L'etichetta e il verdetto di fine partita, cioè la prima riga e l'ultima,
distano appena un fattore dieci. Lo scarto vero compare nella terza riga, la
finestra di ottomila token che il modello legge in una volta sola. Come
mostrano i due rapporti stampati dal programma, questa finestra vale quasi
quattordicimila etichette e centotrentanovemila verdetti di fine partita. Una
finestra di testo che nessuno ha annotato offre quindi [un
tetto di informazione migliaia di volte più alto di quello di una fotografia
con la sua etichetta]{.pt-matita}. Quanto di quel tetto il modello usi davvero
è un'altra questione.

Questi numeri, però, vanno letti con cautela, perché altrimenti promettono più
di quanto possano mantenere.

`````{tab} Elementare

Le quattordicimila etichette e i centotrentanovemila verdetti dicono quanto è
grande la risposta giusta, ma non dicono quanto il modello ne abbia capito:
misurano il diametro del tubo, non l'acqua che ci passa.

E anche il diametro è stimato con generosità. La stima tratta ogni dettaglio
della metà coperta come una sorpresa, mentre molti dettagli non lo sono: se il
ramo si vede per un tratto, disegni il tratto nascosto senza pensarci, e da
quel pezzo non impari niente.

Anche dove la sorpresa c'è, chi riempie il buco può ricavarne pochissimo: sfuma
tutto, indovina una macchia del colore giusto e passa oltre. All'opposto, un
solo «hai sbagliato» detto al momento giusto può insegnare più di mille foto
etichettate male. Trovare il momento giusto, però, è difficile, perché nel
bosco quella frase arriva la sera, quando gli sguardi da correggere sono ormai
centinaia.

Per queste ragioni il confronto vale per le differenze grandi, da dieci volte
in su, e per la tendenza generale, non per i decimali.

`````

`````{tab} Superiore

Le precisazioni sono tre, e vanno tutte nella stessa direzione.

La prima riguarda il valore dei tetti. La quantità $\log_2 K$ è l'entropia
della distribuzione uniforme, cioè un massimo, ma né le etichette reali né i
token hanno una distribuzione uniforme. L'entropia condizionata di un token
dato il contesto è molto minore di $\log_2 V$, e fissa il limite al di sotto
del quale non può scendere la perdita di un modello linguistico, misurata su un
testo che il modello non ha visto. I valori calcolati sono quindi tetti, e il
tetto effettivo è più basso. Una stima classica dice di quanto sia più basso:
per l'inglese Shannon ricava fra $0{,}6$ e $1{,}3$ bit per carattere
{cite}`shannon1951prediction`, e con circa quattro caratteri per token si hanno
fra $2{,}4$ e $5{,}2$ bit per token, invece di $17$. Ne segue che la finestra
da $8192$ token porta fra $8192 \cdot 2{,}4 \approx 2 \cdot 10^4$ e $8192 \cdot
5{,}2 \approx 4 \cdot 10^4$ bit, e non $1{,}4 \cdot 10^5$. Il tetto risulta da
tre a sette volte più basso, ma resta di quattro ordini di grandezza sopra il
bit della ricompensa binaria.

La seconda riguarda il rapporto fra il bersaglio e ciò che si impara.
L'informazione del bersaglio è un limite superiore all'informazione che il
gradiente può trasportare, e non una misura di ciò che la rete acquisisce. Fra
le due quantità intervengono l'ottimizzazione, l'architettura e la scelta del
pretesto. {doc}`Imparare a vedere senza etichette
</VisioneArtificiale/senza-etichette>` ha già mostrato quanto pesi questa
scelta: con le trasformazioni sbagliate un modello risolve il pretesto con una
scorciatoia e non impara niente. Una misura di quanto la rete ha acquisito
esiste, e si ricava dalla lunghezza di descrizione prequenziale trattata in
{doc}`Capire è accorciare </AutoSupervisione/capire-e-accorciare>`: è la
differenza fra la lunghezza del codice uniforme e quella che si ottiene
prevedendo i dati con un modello che li impara mentre li legge.

La terza precisazione, che tornerà nel {doc}`dibattito sul rinforzo
</AutoSupervisione/dibattito-rl>`, riguarda il rinforzo: la povertà del suo
segnale non è solo una questione di quantità. Il bit ricevuto per episodio va
anche assegnato, cioè distribuito fra i passi che hanno contribuito al
risultato, e questo problema, detto **assegnazione del credito** (*credit
assignment*), è difficile indipendentemente dal numero di bit.

`````

## La torta, e la parola che ci hanno cambiato dentro

Il confronto fra le tre forme di apprendimento ha una formulazione celebre, e la
sua storia mostra come il campo abbia cambiato il nome di una delle tre. Nel
dicembre del 2016, a un convegno, Yann LeCun mostra una diapositiva con una
fetta di torta e una frase: «se l'intelligenza è una torta, il grosso della
torta è l'apprendimento non supervisionato, la glassa è l'apprendimento
supervisionato, e la ciliegina è l'apprendimento per rinforzo»
{cite}`lecun2016cake`. L'immagine fa il giro del mondo, e la ciliegina diventa
un modo di dire: anche il {doc}`capitolo sui modelli a energia
</ModelliEnergia/paesaggi-di-oggi>` l'ha già citata di passaggio.

All'ISSCC del 2019, un convegno sui circuiti integrati, LeCun mostra la stessa
diapositiva con una parola cambiata: dove prima c'era «non supervisionato»
adesso c'è «auto-supervisionato». [Il cambiamento è sostanziale]{.pt-matita}, e
LeCun stesso ne ha spiegato la ragione in un testo del 2021, scritto con Ishan
Misra, che è la formulazione più chiara di tutta la questione
{cite}`lecun2021darkmatter`. Secondo i due autori, «non supervisionato» è un
termine mal definito e fuorviante, perché suggerisce che l'apprendimento non
usi alcuna supervisione, mentre in realtà l'auto-supervisione «usa molti più
segnali di correzione di quanti ne usino i metodi supervisionati e per rinforzo
standard».

Questa frase sostiene la stessa tesi dei numeri sull'informazione del
bersaglio, e l'ha scritta proprio chi aveva disegnato la torta.

Il nome tradizionale, d'altra parte, non scompare: resta appropriato per il
raggruppamento, la riduzione della dimensionalità e la stima di densità, che
ottimizzano una funzione del solo dato invece di prevederne una parte a partire
dal resto. La distinzione fra apprendimento non supervisionato e
auto-supervisionato, con le sue zone di confine, è discussa in {doc}`Valutare
un raggruppamento </MachineLearning/valutare-un-raggruppamento>`.

```{admonition} Una nota sulla fonte
:class: note
Della diapositiva del 2016 circolano moltissime riproduzioni, che riportano
tutte la frase allo stesso modo, ma l'originale non è più reperibile online.
L'argomento non si basa su di esso, bensì sul testo del 2021, che è firmato,
datato e leggibile da chiunque. La torta serve come immagine e come riferimento
cronologico, non come prova.
```

## Cinque pretesti, un solo meccanismo

Molti pretesti sono già comparsi, anche se senza questo nome. La tabella ne
raccoglie cinque, uno per ciascun campo in cui torna il gioco di Taylor: le
prime quattro righe rimandano a sezioni già incontrate, l'ultima al capitolo
che viene subito dopo.

| dove | il pretesto | che cosa se ne tiene |
|---|---|---|
| {doc}`GPT, BERT, T5: tre esercizi di pre-addestramento </Transformers/multimodalita>` | coprire una parola, o indovinare la prossima | un modello di linguaggio |
| {doc}`Imparare a vedere senza etichette </VisioneArtificiale/senza-etichette>` | ritrovare il ritaglio gemello, oppure ricostruire i tre quarti coperti | un encoder di immagini |
| {doc}`Imparare senza etichette, nell'audio </Audio/rappresentazioni-auto-supervisionate>` | indovinare il tratto di parlato mascherato | rappresentazioni del suono |
| {doc}`Allineare due spazi </VisioneLinguaggio/allineare-due-spazi>` | riappaiare l'immagine con la sua didascalia | uno spazio comune fra vista e lingua |
| {doc}`World model </WorldModels/overview>` | prevedere come continua la scena | un simulatore interno |

[I pretesti sono cinque e diversi fra loro, ma il meccanismo è uno
solo]{.pt-matita}. Nel linguaggio, poi, le strade sono due: la parola coperta
e la parola successiva. La colonna di mezzo cambia da una riga all'altra,
mentre quella di destra dice quasi sempre la stessa cosa: ciò che si tiene è
una rappresentazione. Una rappresentazione è un vettore che una parte della
rete, detta encoder, calcola a partire da ciascun dato, e che i compiti
successivi usano come ingresso. In formula la rappresentazione è
$\mathbf{h} = f_\theta(\mathbf{x})$, dove $f_\theta$ è l'encoder e
$\mathbf{x}$ è il dato.

Di solito, finito l'addestramento, il pretesto si scarta e si conserva
l'encoder. Fa eccezione il modello di linguaggio che indovina la parola
successiva, perché in quel caso il pretesto coincide con l'uso: generare un
testo equivale a prevederne la parola dopo, e del modello si conserva tutto,
compresa la testa di previsione.

Una riga della tabella, però, sta sul confine. Nell'allineamento fra immagini e
didascalie la risposta giusta non viene da una regola meccanica, perché a
scrivere la didascalia è stata una persona, anche se per altri scopi. Per
questo la letteratura parla di supervisione dal linguaggio naturale, o
supervisione debole: la correzione arriva dalle parole di qualcuno, e non da una
trasformazione del dato. Il caso resta nella tabella perché il meccanismo con
cui il modello si addestra, cioè ritrovare la coppia giusta in mezzo a quelle
sbagliate, è lo stesso dei metodi contrastivi.

C'è poi un sesto caso: l'organismo vivente. Nelle neuroscienze teoriche esiste
un modo di interpretare il cervello, detto **inferenza attiva** (*active
inference*), secondo cui percepire e agire sono due aspetti di uno stesso
compito: indovinare che cosa c'è nel mondo esterno, e muoversi per indovinarlo
meglio. A questa teoria è dedicata la sezione {doc}`Inferenza attiva
</WorldModels/inferenza-attiva>`. Per gli autori che l'hanno formulata in modo
sistematico, imparare «non è fondamentalmente diverso dalla percezione; opera
semplicemente su una scala di tempo più lenta» {cite}`parr2022active`.

Secondo questa teoria, in un essere vivente non esiste una fase di
addestramento separata dall'uso, con le etichette da una parte e il lavoro
dall'altra. Esiste un processo unico, che continua senza interruzioni, e il
bersaglio su cui l'organismo si corregge è il segnale successivo. La teoria è
una delle ipotesi in discussione, e va presa come tale; se fosse corretta,
l'auto-supervisione sarebbe anche il modo in cui impara un organismo, e
l'ingegneria ci sarebbe arrivata per un'altra strada.

L'organismo cerca di mantenere bassa la distanza fra ciò che si aspetta e ciò
che riceve. In quella letteratura questa quantità circola sotto più nomi, che
non sono sinonimi. La **sorpresa** misura quanto fosse improbabile il segnale
ricevuto, secondo il modello del mondo che l'organismo possiede. La sorpresa
però non si può calcolare, e la teoria minimizza al suo posto l'energia libera
variazionale, una quantità che fa da tetto alla sorpresa e che, a differenza di
questa, si può calcolare. L'energia libera non va confusa con l'energia dei
{doc}`modelli a energia </ModelliEnergia/overview>`, che è il voto dato a una
risposta: i due nomi vengono entrambi dalla fisica statistica, ma le due
quantità misurano cose diverse. All'energia libera si collegano, ma soltanto
sotto ipotesi aggiuntive, anche l'errore di predizione e l'entropia, cioè la
sorpresa media.

Il capitolo prosegue in quattro sezioni. {doc}`Le quattro famiglie
</AutoSupervisione/famiglie>` presentano i modi di costruire un pretesto come
risposte a una sola domanda: che cosa impedisce al modello di dare sempre la
stessa risposta. È la stessa domanda con cui si chiudeva il capitolo sui
{doc}`modelli a energia </ModelliEnergia/paesaggi-di-oggi>`, dove ci si
chiedeva che cosa impedisca di dire sì a tutto. {doc}`Il collasso e la misura
</AutoSupervisione/collasso-e-misura>` esaminano che cosa va storto, e come si
capisce se l'addestramento ha funzionato quando il punteggio del pretesto non
dice niente. {doc}`Capire è accorciare </AutoSupervisione/capire-e-accorciare>`
affronta la domanda più scomoda: perché indovinare la parola coperta dovrebbe
insegnare anche qualcos'altro? Una parte del campo risponde che prevedere bene
obbliga a comprimere, e che comprimere obbliga a cogliere la struttura dei
dati. Infine {doc}`la ciliegina </AutoSupervisione/dibattito-rl>` ricostruisce
il dibattito su quanto conti l'apprendimento per rinforzo, se il grosso della
torta è già l'auto-supervisione. Su questo punto ricercatori autorevoli non
sono d'accordo fra loro, e ogni posizione è riportata con il nome di chi l'ha
sostenuta.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- L'auto-supervisione consiste nell'inventare un esercizio la cui risposta
  giusta è già contenuta nei dati: coprire una parola e farla indovinare,
  oppure ritagliare un pezzo di una foto e farlo ritrovare. Nessuno deve
  scrivere la risposta, basta nasconderla. Di solito, alla fine, l'esercizio si
  mette da parte e si tiene ciò che il modello ha dovuto capire per svolgerlo;
  quando l'esercizio consiste nell'indovinare la parola successiva, invece, si
  tiene tutto, perché scrivere un testo è proprio quel compito.
- Il gioco è nato lontano dai calcolatori: nel 1953 serviva a misurare quanto un
  testo fosse facile da leggere, mentre oggi serve a costruire chi lo legge.
- Rispetto agli altri modi di imparare, la differenza che conta è la grandezza
  della correzione che il modello riceve: una parola sola («cardellino») per
  una fotografia intera, oppure mezza fotografia da ricostruire, cioè migliaia
  di dettagli, oppure un «bravo» a fine giornata, che vale per tutta la
  giornata.
- Un programma che chiunque può rieseguire calcola quanto è grande la
  correzione per un solo esempio, il brano di testo che il modello legge in
  una volta: ottomila pezzetti di parola. Quel brano vale quasi quattordicimila
  parole scritte sotto una foto e centotrentanovemila «bravo» di fine giornata,
  cioè quattro zeri di differenza da una parte e cinque dall'altra. Fra la
  parola sotto la foto e il «bravo», invece, c'è appena un fattore dieci.
- I numeri dicono quanto è grande la risposta, non quanto il modello ne ha
  capito: misurano il diametro del tubo, non l'acqua che ci passa.
- L'immagine famosa è la torta di Yann LeCun: il grosso della torta è
  l'auto-supervisione, la glassa è l'apprendimento dalle etichette, la
  ciliegina è l'apprendimento per tentativi e premi. Nel 2016 la parte più
  grande si chiamava «non supervisionata», ed è stato LeCun stesso a cambiarle
  nome, perché la supervisione c'è, ed è anzi più abbondante che con le
  etichette o con i premi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- L'apprendimento auto-supervisionato costruisce un pretesto il cui bersaglio
  si ricava dal dato con un'operazione meccanica, e alla fine ne conserva
  l'encoder $f_\theta$, non il compito. Nel modello di linguaggio
  autoregressivo il pretesto coincide con l'uso, e si conserva anche la testa
  di previsione. Nel linguaggio (parola coperta o successiva) la perdita è la
  cross-entropia dell'apprendimento supervisionato, e cambia solo chi produce
  il bersaglio; nei metodi a maschera sulle immagini può essere anche un errore
  quadratico sui pixel (come nel MAE, il *masked autoencoder*); nei metodi a
  due viste cambiano anche la perdita e l'architettura.
- Il criterio che distingue le tre forme di apprendimento è l'informazione che
  il bersaglio porta in media, e soprattutto il suo denominatore: $\log_2 K
  \approx 10$ bit per immagine per un'etichetta su $K = 1000$ classi; $\log_2 V
  \approx 17$ bit per token per un vocabolario da $V = 128\,000$, cioè circa
  $1{,}4 \cdot 10^5$ bit per una finestra da 8192 token; 1 bit per episodio per
  una ricompensa binaria, indipendentemente dalla lunghezza dell'episodio.
- Sono limiti superiori calcolati nell'ipotesi di distribuzione uniforme,
  quindi tetti e non misure. L'entropia condizionata reale è più bassa: con le
  stime di Shannon per l'inglese, $0{,}6$-$1{,}3$ bit per carattere, la
  finestra scende fra $2 \cdot 10^4$ e $4 \cdot 10^4$ bit. Fra l'informazione
  del bersaglio e l'informazione acquisita intervengono inoltre
  l'ottimizzazione, l'architettura e la qualità del pretesto. Il confronto vale
  quindi per gli ordini di grandezza.
- Nel rinforzo alla scarsità del segnale si aggiunge un problema indipendente,
  l'assegnazione del credito fra i passi di una traiettoria: i bit sono pochi,
  e per giunta vanno distribuiti.
- La torta di LeCun risale al 2016 {cite}`lecun2016cake`, e la sua revisione al
  2019, quando *unsupervised* diventa *self-supervised*. La motivazione si
  trova in {cite}`lecun2021darkmatter`: «unsupervised» è fuorviante perché
  l'auto-supervisione «usa molti più segnali di correzione» del supervisionato
  e del rinforzo.
- Il meccanismo è già comparso in quattro ambiti: il linguaggio, che vi arriva
  per due strade; la visione; l'audio; la visione insieme al linguaggio, dove
  però la didascalia è una supervisione debole. Il quinto, i world model, viene
  subito dopo, e tutti si riconducono a uno schema comune.
```

`````

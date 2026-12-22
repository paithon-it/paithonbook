---
titolo_ricerca: "Harness: passaggio di consegne fra sessioni di agente"
descrizione: "Come un agente lavora a turni senza ricordare il turno prima: la
  routine di sessione, che cosa si scrive per chi viene dopo e quando ripartire
  da capo."
---
# Lavorare a turni: il passaggio di consegne

Per descrivere il problema che voleva risolvere, Young ricorre a un'immagine
sola: un progetto portato avanti da ingegneri che lavorano a turni, in cui ogni
ingegnere che arriva non ricorda nulla di ciò che è successo nel turno
precedente {cite}`young2025harnesses`. Un agente impegnato in un compito lungo
si trova nella stessa condizione. Ogni sua sessione finisce quando la finestra
di contesto è piena, oppure quando il lavoro di quel turno è concluso, e la
sessione successiva riparte con la finestra vuota. Dall'una all'altra passa
soltanto ciò che è stato scritto, e [il modo in cui lo si scrive decide se il
turno successivo comincia subito a lavorare o deve prima indovinare a che punto
è il lavoro]{.pt-matita}.

Il {doc}`primo turno <il-primo-turno>` ha preparato ciò che serve ai
successivi: l'ambiente che si avvia con uno script, l'elenco delle funzionalità
(tutte ancora da fare), il file di avanzamento con la sua prima nota e il primo
salvataggio. I turni che seguono si svolgono tutti allo stesso modo, e per
tutti si pone la stessa scelta: quando la finestra si riempie, riassumere il
contesto e continuare, oppure fermarsi e ripartire da capo.

## La routine del turno

Nell'harness di Young ogni sessione comincia con le stesse operazioni, che le
sue istruzioni elencano una per una. Per prima cosa controlla in quale cartella
si trova: l'ambiente in cui gira le permette di modificare soltanto i file di
quella cartella, e così la isola dal resto della macchina. Poi legge la storia
recente del repository e il file di avanzamento, per sapere su che cosa si è
lavorato negli ultimi turni. Dall'elenco delle funzionalità, che il primo turno
ha scritto in ordine di priorità, sceglie la prima fra quelle non ancora
riuscite. Infine, prima di modificare qualunque cosa, avvia l'applicazione con
lo script del primo turno e ne fa una prova di base, come farebbe un utente.
Nel codice d'esempio di Anthropic la sessione riprova anche una o due
funzionalità già segnate come riuscite, scelte fra quelle fondamentali
{cite}`anthropic2025autonomouscoding`.

Se il turno precedente ha lasciato qualcosa che non funziona, la funzionalità
corrispondente torna fra quelle non riuscite e va riparata subito, prima di
costruirci sopra altro codice. Solo dopo queste verifiche la sessione comincia
a lavorare, e lo fa su **una funzionalità sola**.

Anche la fine del turno segue uno schema fisso. La sessione salva il lavoro
nella storia di git, con un messaggio che dice che cosa è cambiato, e aggiorna
il file di avanzamento. Il codice salvato deve essere in uno stato pulito, che
Young descrive come adatto a essere integrato nel ramo principale, cioè nella
versione del codice che tutti considerano buona. In concreto, è uno stato in
cui il codice non ha difetti gravi, è ordinato e documentato, e il turno
successivo può cominciare subito una funzionalità nuova, senza dover prima
rimettere in ordine ciò che ha lasciato quello precedente.

La storia di git serve anche a tornare indietro. Young osserva che, grazie ai
salvataggi e ai loro messaggi, il modello poteva annullare le modifiche
sbagliate e riportare il codice a uno stato in cui funzionava.

Lavorare su una funzionalità per turno protegge dal primo dei guasti che Young
aveva osservato: il tentativo di svolgere tutto il lavoro in una volta. Una
sessione che porta avanti cinque lavori insieme, se la finestra si esaurisce
prima della fine, li lascia tutti e cinque a metà, e nessuno si può provare.
Una sessione che ne comincia uno solo, invece, lo porta fino alla prova, lo
salva e lo annota: se la finestra si esaurisce prima, resta incompleto soltanto
quel lavoro, e l'elenco delle funzionalità dice quale: è la prima ancora
aperta.

Questa protezione funziona solo se ogni funzionalità si può completare in una
sessione, che è la dimensione richiesta dal primo turno alle voci
dell'elenco. Il lavoro diventa così una sequenza di unità che si concludono una
dopo l'altra, e [un'unità conclusa non ha bisogno di essere
ricordata]{.pt-matita}: alla sessione successiva basta leggerne il risultato.

`````{tab} Elementare

Ogni mattina l'artigiano nuovo compie le stesse operazioni, sempre nello stesso
ordine. Guarda dove si trova e quale banco è il suo, e non tocca gli attrezzi
degli altri banchi. Legge poi le ultime pagine del registro: ieri lo scaffale
numero dodici è stato finito, mentre il tredici non ha passato la prova della
dima, perché la colla non teneva, ed è stato rimesso com'era la mattina. Dal
foglio dell'ordine, dove i pezzi sono elencati dal più urgente al meno urgente,
sceglie il primo non ancora spuntato. Prima di cominciare accende la macchina e
taglia un listello di prova: se ieri qualcuno ha spostato la guida della sega,
se ne accorge subito.

Rimette poi sulla dima uno o due mobili già spuntati, quelli su cui poggia il
resto, perché montare un pezzo nuovo accanto a uno vecchio può averlo spinto
fuori squadra. Se uno dei due non passa più la prova, l'artigiano gli toglie la
spunta e lo ripara prima di ogni altra cosa.

Solo a quel punto lavora a un pezzo, uno solo, e lo porta fino in fondo,
compresa la prova sulla dima. Il pezzo deve essere della misura di una
giornata: se è più grande, a sera resta a metà, comunque si organizzi il lavoro.

La sera l'artigiano pulisce il banco e rimette gli attrezzi ai loro ganci,
perché quello di domani deve poter cominciare subito, senza passare la prima
ora a togliere i trucioli di oggi. Se il pezzo ha passato la dima, lo mette poi
in fila con gli altri, spunta la casella e scatta una fotografia della bottega
in ordine. Se invece non l'ha passata, rimette il banco com'era la mattina, e
la fotografia buona resta quella di ieri. In tutti e due i casi scrive sul
registro che cosa ha fatto e che cosa non è riuscito.

Un artigiano che comincia cinque pezzi insieme e a sera non ha finito lascia
invece cinque pezzi a metà. Sul registro può scrivere soltanto «lavorato su
cinque cose», un'annotazione che non serve a nessuno, e la mattina dopo il nuovo
artigiano deve capire, pezzo per pezzo, a che punto è ciascuno. Chi fa i pezzi
uno dopo l'altro, a sera ne ha al più uno a metà, e sa dire quale.

La routine, però, da sola non garantisce tre cose. La prima è che il banco sia
davvero pulito: a dirlo è l'artigiano stesso, la sera, quando ha fretta di
tornare a casa, e se nessun altro controlla resta soltanto la sua parola. La
seconda è che il banco torni davvero com'era: rimetterlo in ordine riporta a
posto i pezzi di legno, ma non la colla aperta lasciata ad asciugare né la
macchina regolata in un altro modo. La terza è che due artigiani, a due banchi
diversi, scelgano pezzi diversi: ciascuno tocca soltanto i pezzi del suo banco,
ma dal foglio possono prendere tutti e due lo stesso pezzo, se nessuno dei due
ci scrive sopra il proprio nome prima di cominciare.

`````

`````{tab} Superiore

La routine si può descrivere come un protocollo con precondizioni e
postcondizioni. Nella notazione dell’{doc}`anatomia dell'harness <overview>`,
la sessione $k \ge 1$ legge $M_k = (F, \mathbf{p}_{k-1}, R_{k-1}, c_{k-1})$,
cioè l'elenco, il vettore degli esiti, il registro e il commit lasciati dalla
sessione $k - 1$, e produce $M_{k+1} = (F, \mathbf{p}_k, R_k, c_k)$. La
sessione:

1. verifica le precondizioni su $c_{k-1}$: l'ambiente si ricostruisce con
   `init.sh` e una prova minima ha esito positivo; inoltre, per un sottoinsieme
   $J$ delle voci con $p_{k-1,j} = 1$, riesegue i collaudi $V_j$ e riporta a
   $0$ le voci che falliscono (nel codice d'esempio $|J|$ vale uno o due). Se
   qualche verifica fallisce, la voce della sessione è la riparazione;
2. altrimenti sceglie $i = \min\{\, j : p_{k-1,j} = 0 \,\}$, la prima voce
   aperta nell'ordine di $F$ (si può scegliere anche prima delle verifiche,
   purché queste precedano ogni modifica);
3. lavora sulla voce, producendo le modifiche $D_k$, ed esegue sul codice
   modificato $V_i$, cioè i passi di prova di $f_i$;
4. se $V_i = 1$, salva $c_k = c_{k-1} \oplus D_k$ e pone $p_{k,i} = 1$;
   altrimenti riporta i file a $c_k = c_{k-1}$, con $p_{k,i} = 0$. In entrambi
   i casi annota in $R_k$ che cosa è successo e perché.

La postcondizione è l'invariante dello stato pulito: su $c_k$ l'ambiente si
ricostruisce, i collaudi $V_j$ rieseguiti hanno esito positivo e $R_k$
descrive $c_k$. Il protocollo di Young non prevede uno stato per la voce che
fallisce sempre, per cui al passo 2 la stessa voce viene scelta di nuovo a
ogni sessione. Un harness che prevede questo stato dichiara bloccata la voce
dopo un numero fissato di tentativi, e la affida a una persona.

Il protocollo si può confrontare con una transazione di un database
{cite}`gray1981transaction,haerder1983principles`. L'analogia vale solo in
parte, e i punti in cui non regge indicano che cosa manca al protocollo.
L’*atomicità* (nella storia entra un'unità verificata, oppure niente) e la
*consistenza* (ogni commit rispetta l'invariante) valgono soltanto se a
rifiutare un commit che non le rispetta è un controllo esterno al modello. In
un database le garantisce il sistema stesso; qui il protocollo
le chiede all'agente, e la clausola «$R_k$ descrive $c_k$» non si può
verificare automaticamente. Il ritorno a $c_{k-1}$ ripristina i file, ma non lo
stato dell'ambiente $E$: un database di prova modificato, un pacchetto
installato o un processo rimasto in esecuzione sopravvivono al ritorno. La
*durabilità* è quella della storia di git. L’*isolamento*, infine, manca. Un
*worktree* separato per ogni sessione, come quello della sezione sul
{doc}`loop engineering </IngegneriaLLM/loop-engineering>`, separa i file ma non
le risorse, e due sessioni parallele che eseguono il passo 2 sullo stesso
$\mathbf{p}_{k-1}$ scelgono la stessa voce, perché la scelta è una lettura
seguita da una scrittura, senza alcun blocco.

Una voce per sessione è un **limite al lavoro in corso** (*work in progress
limit*) pari a uno. La sua prima giustificazione sta nel modo in cui una
sessione si interrompe. Se la finestra si esaurisce prima della fine e le voci
sono state svolte una dopo l'altra, ne resta aperta al più una, qualunque sia
il numero di voci tentate; se invece le voci sono state intrecciate, restano
aperte tutte. Una voce aperta non ha un esito, né $V_i = 1$ né $V_i = 0$, e il
suo stato si può trasmettere solo a parole, il che è proprio ciò che il
protocollo vuole evitare. Il limite a uno esclude l'intreccio per costruzione,
ma non basta se la singola voce eccede il budget della sessione. Occorre quindi
anche che ogni voce stia nel budget, e la condizione va imposta sul caso
peggiore e non in media: è la granularità richiesta all'elenco. La seconda
giustificazione riguarda il costo, e discende dal calcolo dei token di una
sessione.

`````

## Che cosa si scrive per chi viene dopo

Il turno successivo riceve tre memorie diverse. L'elenco delle funzionalità
dice **che cosa** è stato fatto e che cosa no. Il file di avanzamento dice
**dove** si è arrivati e che cosa fare adesso: l'ultima funzionalità su cui si
è lavorato, ciò che si è rotto, ciò che blocca il lavoro e il prossimo passo.
La storia di git dice **come** ci si è arrivati, perché conserva ogni
salvataggio con il suo messaggio e permette di tornare a uno stato in cui tutto
funzionava.

Una quarta memoria, il **perché**, si perde facilmente se nessuno la scrive.
[Il codice sopravvive alla sessione, la ragione di una scelta no]{.pt-matita}:
se un'alternativa è stata scartata per un buon motivo e il motivo non è
annotato, la sessione successiva vede soltanto un codice che le sembra
migliorabile, e lo «migliora» ripetendo l'errore che quella scelta
evitava.

Il rimedio è semplice: un file delle decisioni, in cui ogni decisione occupa
una riga con la sua ragione e l'alternativa scartata. Nello sviluppo del
software un documento di questo tipo si chiama *architecture decision record*
{cite}`nygard2011adr`. Una riga potrebbe essere questa: «I prezzi si tengono
in centesimi interi. Scartati gli euro con la virgola: i numeri con la virgola,
nel computer, non sono esatti (0,1 più 0,2 non fa 0,3), e un confronto o un
arrotondamento al centesimo può sbagliare.»

Nel primo tentativo di Young, a passare da una finestra all'altra era un
riassunto. Il modello scrive sia il riassunto sia il file di avanzamento, ed
entrambi perdono qualcosa; il secondo ha però un vantaggio preciso, che dipende
dal momento in cui si scrive e dal materiale da cui parte. Il riassunto si
scrive quando la finestra è piena, in un punto qualunque del lavoro, e
comprende tutto ciò che la finestra contiene, compresi i tentativi abbandonati:
che cosa tenere lo decide il modello sul momento. Il file di avanzamento si
scrive invece in un momento stabilito, la fine di un'unità di lavoro, riguarda
un lavoro appena verificato e segue lo schema richiesto dalle istruzioni. In
sintesi, il riassunto è la compressione di una conversazione, mentre il file
di avanzamento è un passaggio di consegne.

`````{tab} Elementare

La mattina il nuovo artigiano ha in mano tre cose. Il foglio dell'ordine, con
le sue caselle, gli dice che cosa è già fatto. Il registro gli dice a che punto
si è arrivati: «il tredici non tiene con questa colla; domani si prova con le
viti». La fila delle fotografie, una per ogni sera, gli mostra come la bottega è
cambiata giorno dopo giorno, e gli permette di tornare a una sera in cui tutto
funzionava.

In fondo al registro c'è anche una pagina a parte, quella delle decisioni: «i
ripiani si fissano con le viti, non con la colla a caldo: la colla a caldo non
regge trenta libri, provata e scartata il tre marzo». Senza quella riga,
l'artigiano nuovo vede le viti e pensa che con la colla a caldo farebbe prima e
meglio; la usa, e la settimana dopo i ripiani cedono. Il mobile, infatti,
mostra le viti, ma non dice perché sono state scelte.

Il registro, inoltre, si scrive la sera, con calma, dopo la prova sulla dima, e
riguarda un pezzo di cui si sa già com'è andato. Il foglio di riassunto che si
scrive a metà giornata, quando il tavolo è ormai pieno di fogli, è un'altra
cosa: si scrive di fretta, riguarda tutto quello che c'è sul tavolo, comprese
le prove venute male, e chi lo scrive decide sul momento che cosa tenere. Lo
stesso artigiano scrive l'uno e l'altro; quello che cambia è quando lo scrive,
e su che cosa.

`````

`````{tab} Superiore

Le quattro memorie sono componenti dello stato persistente con funzioni
distinte, e si possono ricostruire in misura diversa. $F$ e $\mathbf{p}$ dicono
che cosa è stato fatto; $R$ dice, in linguaggio naturale, dove si è arrivati;
la storia $c_0, \dots, c_{k-1}$ dice come, e fornisce i punti a cui tornare; il
file delle decisioni dice perché. Gli esiti e lo stato del lavoro si potrebbero
in linea di principio ricostruire, con un certo costo: i primi rieseguendo i
collaudi, il secondo leggendo il codice e la storia. Il perché, invece, non si
ricostruisce: osservata nel codice, un'alternativa scartata è indistinguibile
da un'alternativa mai considerata, e l'informazione che le distingue esiste
solo se qualcuno l'ha scritta. Per questo il perché è la memoria che si perde
per prima.

Riassunto e registro sono entrambi compressioni con perdita del contesto,
scritte dal modello, e differiscono per tre parametri. Il primo è il momento:
il riassunto si scrive quando il contesto supera una soglia, cioè in un istante
che non coincide con alcun confine del lavoro, mentre il registro si scrive al
confine di un'unità chiusa, dopo $V_i$. Il secondo è l'ingresso: il riassunto
comprime l'intero contesto, compresi i tentativi abbandonati, mentre il
registro descrive $D_k$ e l'esito di $V_i$. Il terzo è lo schema: il riassunto
segue un criterio implicito, il registro quello imposto dalle istruzioni. In
Young, però, quello schema resta testo libero (il file è
`claude-progress.txt`), e quindi, a differenza dell'elenco, il registro non si
può controllare in modo automatico.

`````

## Compattare o ripartire da capo

In un compito lungo la finestra prima o poi si riempie, e l'harness deve
stabilire in anticipo che cosa fare quando succede. Le strategie possibili sono
due, e corrispondono a due delle operazioni del {doc}`context engineering
</IngegneriaLLM/context-engineering>`: comprimere ciò che resta nella finestra,
oppure scriverlo all'esterno e ripartire.

**Compattare** vuol dire mantenere una sola sessione lunga e, quando il
contesto supera una soglia, riassumere la cronologia all'interno della sessione
stessa e continuare. La continuità si conserva, ma una parte dei dettagli si
perde, e non sempre si sa quale. **Ripartire da capo** vuol dire chiudere la
sessione a un confine naturale del lavoro, la fine di una funzionalità, e
aprirne una nuova con la finestra vuota, che legge il file di avanzamento,
l'elenco e la storia. La sessione nuova parte così da un contesto pulito, a
condizione che basti ciò che è stato scritto.

Le due strategie si possono combinare: si apre una sessione per ogni
funzionalità, e la compattazione interviene solo come protezione, per la
funzionalità che richiede più iterazioni del previsto.

Prithvi Rajasekaran, che in Anthropic ha costruito harness per lavori di molte
ore, riferisce che la scelta dipende dal modello {cite}`rajasekaran2026harness`.
Alcuni modelli, quando si avvicinano a quello che ritengono il limite della
propria finestra, tendono a concludere il lavoro in fretta, e Rajasekaran
chiama questo comportamento **ansia da contesto** (*context anxiety*). In un
modello del settembre 2025 (Claude Sonnet 4.5) l'ha riscontrato in misura tale
da rendere indispensabile la ripartenza da capo: la compattazione, scrive,
conserva la continuità ma non dà al modello un contesto pulito, e l'ansia può
restare. In un modello di due mesi dopo (Claude Opus 4.5) il comportamento era
in gran parte scomparso da solo, e Rajasekaran ha potuto eliminare le
ripartenze ed eseguire tutto il lavoro come una sola sessione continua,
lasciando alla compattazione automatica il compito di liberare spazio quando
serviva.

Sono osservazioni nate dal suo lavoro, non misure, e i nomi dei modelli sono
soltanto esempi di oggi. La lezione, però, resta valida più a lungo: la
strategia per la memoria è un componente dell'harness e, come ogni componente,
dipende dal modello a cui serve.

C'è poi un calcolo che vale per qualunque modello, quello dei token letti. Un
modello linguistico non ricorda niente fra una chiamata e l'altra: a ogni
iterazione del ciclo riceve di nuovo l'intero contesto, con le istruzioni e la
cronologia, e lo rilegge da capo. Se la cronologia cresce di una quantità fissa
a ogni iterazione, ogni iterazione costa un po’ più della precedente, e il costo
di una sessione cresce con il quadrato della sua lunghezza: una sessione lunga
il doppio legge quasi quattro volte tanto. Ad esempio, se a ogni iterazione si
aggiunge un foglio, la prima legge un foglio, la seconda due, e così via:
dieci iterazioni leggono in tutto cinquantacinque fogli, e venti ne leggono
duecentodieci.

Un programma esegue questo calcolo su numeri tondi, scelti per mostrare la
forma del costo e non misurati su un sistema reale: un compito di sessanta
iterazioni, istruzioni fisse di cinquemila token, tremila token in più a ogni
iterazione e una finestra di centomila. Il programma confronta quattro
strategie. Nella prima non si fa nulla. Nella seconda e nella terza si compatta
il contesto quando supera, rispettivamente, l'ottanta e il cinquanta per cento
della finestra, con un riassunto di quattromila token, e nel calcolo entra
anche la chiamata che scrive il riassunto. Nella quarta si riparte da capo a
ogni funzionalità conclusa, ogni quindici iterazioni, e ogni sessione legge
all'inizio duemila token, fra registro, voci aperte dell'elenco e storia
recente, che si aggiungono alle istruzioni fisse. Per ciascuna strategia il
programma stampa il picco, cioè il contesto più grande letto in una volta, e il
totale dei token letti, sommati iterazione per iterazione; stampa infine il
costo di due funzionalità svolte nella stessa sessione.

```python
import math

# Un modello a numeri tondi, non una misura: a ogni iterazione il modello
# rilegge tutto il contesto, e la cronologia cresce della sua risposta e
# dell'esito di uno strumento.
FINESTRA = 100_000      # token che il modello legge al massimo in una volta
FISSO = 5_000           # istruzioni e strumenti, riletti a ogni iterazione
CRESCITA = 3_000        # quanto cresce la cronologia a ogni iterazione
ITERAZIONI = 60         # la lunghezza del compito
RIASSUNTO = 4_000       # la cronologia compattata diventa un riassunto
REGISTRO = 2_000        # registro, voci aperte dell'elenco, storia recente
PER_SESSIONE = 15       # iterazioni di una sessione: una funzionalità

def senza_niente():
    letti, storia, contesti = 0, 0, []
    for t in range(ITERAZIONI):
        contesto = FISSO + storia
        if contesto > FINESTRA:          # non ci sta più: il lavoro si ferma
            break
        contesti.append(contesto)
        letti += contesto
        storia += CRESCITA
    return letti, contesti

def con_compattazione(soglia):
    letti, storia, contesti, volte, per_riassunti = 0, 0, [], 0, 0
    for t in range(ITERAZIONI):
        if FISSO + storia > soglia * FINESTRA:
            per_riassunti += FISSO + storia   # la chiamata che lo scrive
            storia, volte = RIASSUNTO, volte + 1
        contesto = FISSO + storia
        contesti.append(contesto)
        letti += contesto
        storia += CRESCITA
    return letti + per_riassunti, contesti, volte, per_riassunti

def con_ripartenza(iterazioni=ITERAZIONI, per_sessione=PER_SESSIONE):
    letti, contesti = 0, []
    for t in range(iterazioni):
        dentro = t % per_sessione        # iterazioni già fatte nella sessione
        contesto = FISSO + REGISTRO + dentro * CRESCITA
        contesti.append(contesto)
        letti += contesto
    return letti, contesti, math.ceil(iterazioni / per_sessione)

def it(n):                               # 1648000 -> 1.648.000
    return f"{n:,}".replace(",", ".")

a, ca = senza_niente()
b, cb, volte, _ = con_compattazione(0.8)
b5, cb5, volte5, scrivere5 = con_compattazione(0.5)
c, cc, sessioni = con_ripartenza()
meta = len(ca) // 2
print(f"senza niente: si ferma dopo {len(ca)} iterazioni "
      f"di {ITERAZIONI}, "
      f"letti {it(a)} ({it(sum(ca[:meta]))} nelle prime {meta})")
print(f"compattazione all'80%: {volte} riassunti, picco {it(max(cb))}, "
      f"letti {it(b)}")
print(f"compattazione al 50%: {volte5} riassunti, picco {it(max(cb5))}, "
      f"letti {it(b5)} ({it(scrivere5)} per scriverli)")
print(f"ripartenza: {sessioni} sessioni, picco {it(max(cc))}, letti {it(c)}")
print(f"letti per iterazione, in media: {it(b // ITERAZIONI)}, "
      f"{it(b5 // ITERAZIONI)}, {it(c // ITERAZIONI)}")

# Due voci nella stessa sessione, contro due sessioni da una voce.
insieme = con_ripartenza(2 * PER_SESSIONE, 2 * PER_SESSIONE)[0]
separate = con_ripartenza(2 * PER_SESSIONE, PER_SESSIONE)[0]
print(f"due voci: {it(insieme)} in una sessione, {it(separate)} in due")
```

```text
senza niente: si ferma dopo 32 iterazioni di 60, letti 1.648.000 (440.000 nelle prime 16)
compattazione all'80%: 2 riassunti, picco 80.000, letti 2.538.000
compattazione al 50%: 4 riassunti, picco 50.000, letti 1.864.000 (206.000 per scriverli)
ripartenza: 4 sessioni, picco 49.000, letti 1.680.000
letti per iterazione, in media: 42.300, 31.066, 28.000
due voci: 1.515.000 in una sessione, 840.000 in due
```

Senza alcuna strategia il lavoro si ferma dopo trentadue iterazioni, perché la
trentatreesima non entra più nella finestra. A quel punto il modello ha già
letto più di un milione e mezzo di token, quasi quattro volte quelli letti
nelle prime sedici iterazioni, cioè nella prima metà di quelle svolte. La
compattazione all'ottanta per cento arriva fino in fondo al compito, ma prima
di ogni riassunto lascia crescere il contesto fino alla soglia. Per questo
legge in media più di quarantamila token per iterazione, con punte di
ottantamila. Sui contesti lunghi, poi, la qualità cala, come ha già mostrato
la {doc}`sezione sul contesto come interfaccia </Agenti/context-engineering>`.
La ripartenza legge circa un terzo in meno e non supera la metà della finestra.

Il risultato del confronto, però, [dipende dalla frequenza con cui si taglia il
contesto più che dalla strategia]{.pt-matita}. La compattazione al cinquanta
per cento interviene più o meno ogni quindici iterazioni, come la ripartenza, e
legge poco più di questa: la differenza è dovuta tutta alle chiamate che
scrivono i riassunti. Due funzionalità svolte nella stessa sessione, infine,
leggono quasi il doppio di due sessioni con una funzionalità ciascuna, perché
la seconda si svolge su un contesto già occupato dalla prima. È questa la
seconda ragione del limite di una funzionalità per turno.

La scelta fra compattare e ripartire, allora, non si decide con questi numeri:
dipende dalla qualità di ciò che passa oltre il taglio, e dal modello. La
{numref}`fig-harness-turni` mostra l'andamento di tre delle strategie,
iterazione dopo iterazione.

```{figure} ../figures/harness-turni.svg
:name: fig-harness-turni
:alt: "Tre corsie, una per strategia, con le iterazioni del compito in orizzontale e l'occupazione della finestra in verticale. Nella prima, senza strategie, la linea sale dritta fino al tetto della finestra e si interrompe dopo 32 iterazioni, dopo aver letto 1.648.000 token. Nella seconda, con la compattazione all'ottanta per cento, la linea sale fino alla soglia, crolla al riassunto e risale, 2 volte, per 2.538.000 token letti in tutto, compresi quelli riletti per scrivere i riassunti. Nella terza, con la ripartenza a ogni funzionalità, la linea sale e torna in basso a ogni nuova sessione, 4 denti di sega che restano sotto la linea della metà della finestra, per 1.680.000 token letti."
:width: 95%

L'occupazione della finestra a ogni iterazione, senza strategie, con la
compattazione all'ottanta per cento e con la ripartenza a ogni funzionalità:
la linea che sale dritta e si ferma, quella che risale fino alla soglia dopo
ogni riassunto, e i denti di sega delle sessioni che ripartono dal file di
avanzamento.
```

`````{tab} Elementare

Il tavolo dell'artigiano ha una grandezza fissa, e lui lavora in un modo
strano: a ogni mossa rilegge da capo tutti i fogli che ci sono sopra, perché da
una mossa all'altra non ricorda niente. Dopo ogni mossa sul tavolo arriva un
foglio nuovo e nessun foglio se ne va, così ogni mossa costa un po’ più della
precedente, e una giornata lunga il doppio costa quasi quattro volte tanto. Se
nessuno interviene, prima o poi il tavolo si riempie e il lavoro si ferma.

Una prima soluzione è sgomberare il tavolo: quando è quasi pieno, l'artigiano
rilegge tutto un'ultima volta, scrive su un foglio un riassunto di quello che
c'era, butta via il resto e continua. Il metodo funziona, ma l'artigiano scrive
il riassunto di fretta, nel mezzo del lavoro, e qualcosa che contava finisce
nel cestino. La seconda soluzione è finire il pezzo e smontare dal turno: a
ogni pezzo finito il tavolo si svuota, e il pezzo successivo comincia con il
tavolo libero e il registro aperto, cioè con poche righe scritte con calma dopo
la prova sulla dima. In questo caso tutto il rischio sta nel registro: se ieri
qualcuno ha dimenticato di scrivere che la colla nuova non tiene, oggi nessuno
lo sa.

Quale delle due soluzioni costi meno dipende soprattutto da quanto spesso si
sgombera il tavolo. Chi aspetta che sia quasi del tutto pieno lavora a lungo su
un tavolo affollato, e a ogni mossa rilegge una montagna di fogli. Chi sgombera
quando il tavolo è pieno a metà rilegge poco: quasi quanto chi smonta a ogni
pezzo, più la rilettura completa che ogni riassunto richiede. Per la stessa
ragione due pezzi fatti nella stessa giornata costano più di due giornate con
un pezzo ciascuna: il secondo pezzo si fa su un tavolo già pieno dei fogli del
primo.

Conta anche quanto è lungo ciò che l'artigiano legge la mattina, prima di
cominciare. Se ogni giorno rilegge per intero il foglio dell'ordine, che ha
duecento righe, e tutto il registro, che si allunga di giorno in giorno,
ripartire smette di costare poco. Conviene allora leggere soltanto le prime
righe non spuntate del foglio e, ogni tanto, riassumere le pagine vecchie del
registro, con calma, a fine giornata. Anche questo è uno sgombero, fatto però
al momento giusto.

Infine, non tutti gli artigiani si comportano allo stesso modo. Alcuni, quando
vedono che il tavolo si riempie, si agitano e chiudono il lavoro in fretta,
anche se c'è ancora posto. Con loro sgomberare non basta, perché un tavolo
sgomberato non è un tavolo nuovo, e la fretta resta: conviene farli ripartire
da un tavolo vuoto, con un pezzo nuovo. Altri non ci fanno caso, e con loro
basta sgomberare quando serve.

`````

`````{tab} Superiore

Un modello autoregressivo non conserva alcuno stato fra una chiamata e
l'altra: a ogni iterazione il ciclo gli invia di nuovo il contesto intero, e il
costo di un'iterazione, misurato in token letti, è la lunghezza di quel
contesto. Siano $\phi$ il contesto fisso (istruzioni, catalogo degli
strumenti), $d$ la crescita della cronologia per iterazione e $W$ la finestra.
In assenza di interventi il contesto all'iterazione $t$, contata a partire da
zero, è $C_t = \phi + t d$, e i token letti in $T$ iterazioni sono

$$
L(T) = \sum_{t=0}^{T-1} (\phi + t d) = T \phi + d\,\frac{T(T-1)}{2},
$$

una quantità quadratica in $T$. Il lavoro si interrompe al primo $t$ per cui
$\phi + t d > W$, cioè dopo $\lfloor (W - \phi)/d \rfloor + 1$ iterazioni, che
con i valori del programma sono $32$.

Compattazione e ripartenza tagliano il contesto e ne conservano oltre il
taglio una versione compressa. La compattazione conserva un riassunto di $s$
token, e interviene quando il contesto supererebbe la frazione $\sigma$ della
finestra; la ripartenza conserva un registro di $r$ token, e interviene ogni
$g$ iterazioni. Su un ciclo compreso fra due tagli il contesto medio è

$$
\bar{C}_{\text{rip}} = \phi + r + d\,\frac{g - 1}{2},
\qquad
\bar{C}_{\text{comp}} = \phi + s + d\,\frac{n - 1}{2},
\quad n \approx \frac{\sigma W - \phi - s}{d} + 1 .
$$

Con $\phi = 5000$, $d = 3000$, $r = 2000$ e $g = 15$ la ripartenza dà
$\bar{C}_{\text{rip}} = 28.000$; con $s = 4000$ la compattazione ha cicli di
circa ventiquattro iterazioni per $\sigma = 0{,}8$ e di circa quattordici per
$\sigma = 0{,}5$. A parità di lunghezza del ciclo le due formule differiscono
soltanto per $r - s$. Alla compattazione si aggiunge però la chiamata che
scrive il riassunto, che rilegge il contesto intero: circa $\sigma W$
token per ogni taglio. Ne segue che a fissare il costo è la frequenza del
taglio, non il nome della strategia.

Il calcolo si basa sull'ipotesi che $r$ sia costante. In realtà $r$ è ciò che
la sessione legge all'avvio, e cresce: il registro si allunga di sessione in
sessione, e un elenco di duecento voci letto per intero occupa decine di
migliaia di token. Con $r$ di quest'ordine di grandezza la ripartenza costa per
iterazione più della compattazione e, se $r$ cresce linearmente con il numero
di sessioni, il termine quadratico ricompare, questa volta nel numero delle
sessioni anziché in quello delle iterazioni. Un avvio ben progettato legge
dell'elenco soltanto le prime voci aperte, e del registro una versione ridotta.
Ridurre il registro, a sua volta, è una forma di compattazione, eseguita però
al confine di un'unità di lavoro anziché a metà del lavoro.

Lo stesso calcolo fornisce la seconda giustificazione del limite al lavoro in
corso. Se $L$ si calcola sul contesto fisso $\phi + r$, svolgere $m$ voci di $g$
iterazioni in una sola sessione costa, rispetto a $m$ sessioni da una voce
ciascuna,

$$
L(mg) - m\,L(g) = d\, g^2\, \frac{m(m-1)}{2}
$$

token in più. Con $m = 2$ e i valori del programma la differenza è di
$675.000$ token, cioè $1.515.000$ contro $840.000$.

Due variabili restano escluse dal calcolo, e sono quelle che decidono. La prima
è la qualità di ciò che attraversa il taglio: riassunto e registro sono
compressioni con perdita, che differiscono per il momento, l'ingresso e lo
schema. La seconda è la dipendenza dal modello. Un modello che anticipa la
chiusura del lavoro quando il contesto si avvicina al limite rende la
compattazione insufficiente, perché, secondo l'osservazione di Rajasekaran, il
riassunto conserva la continuità ma non dà un contesto pulito
{cite}`rajasekaran2026harness`. La cache del prefisso, descritta nella
{doc}`sezione sul context engineering </IngegneriaLLM/context-engineering>`,
cambia i pesi del calcolo: riduce il prezzo dei token riletti fra un taglio e
l'altro, mentre dopo ogni taglio tutto ciò che segue il prefisso fisso è nuovo,
e la cache non lo contiene; non cambia però né la finestra né il calo di
qualità sui contesti lunghi. Il {doc}`conto di un compito <il-conto>` ripete il
calcolo includendo la cache e i prezzi.

`````

Il turno, la sua routine e il passaggio di consegne funzionano solo se il segno
di «fatto» sull'elenco indica davvero un lavoro concluso. A metterlo, però, è
lo stesso modello che ha svolto il lavoro: che cosa renda vero quel segno è la
domanda del {doc}`collaudo <finito-vuol-dire-collaudato>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Ogni turno comincia allo stesso modo: l'artigiano guarda dove si trova, legge
  il registro, cerca il primo pezzo non spuntato e prova che la macchina
  funzioni e che i mobili già fatti passino ancora la dima. Se qualcosa si è
  rotto, lo ripara prima di tutto il resto.
- Un pezzo per turno, portato fino in fondo e della misura di una giornata: chi
  intreccia cinque pezzi, a sera ne ha cinque a metà; chi li fa uno dopo
  l'altro, al più uno.
- La sera si pulisce il banco. Se il pezzo passa la dima, si spunta la casella
  e si scatta la fotografia; altrimenti si rimette tutto com'era. In tutti e
  due i casi si scrive il registro.
- Chi viene dopo riceve il foglio dell'ordine (che cosa), il registro (dove),
  le fotografie (come) e la pagina delle decisioni (perché). Il perché è la
  prima cosa a perdersi: il mobile non lo dice.
- Il registro scritto la sera, con calma e dopo la dima, vale più di un
  riassunto scritto di fretta a metà giornata.
- Sgomberare il tavolo o ripartire da un tavolo vuoto costano più o meno lo
  stesso, se si sgombera con la stessa frequenza. A decidere fra i due sono
  allora ciò che passa da un tavolo all'altro, la lunghezza di ciò che si
  rilegge la mattina e il tipo di artigiano.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il protocollo: la sessione $k$ legge $M_k = (F, \mathbf{p}_{k-1}, R_{k-1},
  c_{k-1})$, verifica le precondizioni (l'ambiente, una prova minima, i
  collaudi $V_j$ rieseguiti su un sottoinsieme delle voci riuscite), lavora su
  una sola voce, la verifica, e pone $c_k = c_{k-1} \oplus D_k$ se $V_i = 1$,
  altrimenti $c_k = c_{k-1}$. La postcondizione è lo stato pulito che Young
  chiede al modello {cite}`young2025harnesses`.
- Letto come una transazione, il protocollo ha atomicità e consistenza solo con
  un controllo esterno al modello; il ritorno ripristina i file, non
  l'ambiente; la durabilità viene dalla storia di git; fra sessioni parallele
  non c'è isolamento.
- Una voce per sessione: a finestra esaurita resta aperta al più una voce, e
  $m$ voci svolte insieme costano $d g^2 m(m-1)/2$ token in più di $m$
  sessioni.
- Le quattro memorie sono l'elenco con gli esiti (che cosa), il registro
  (dove), la storia (come) e le decisioni (perché, che non si ricostruisce dal
  codice).
- $L(T) = T\phi + dT(T-1)/2$; il contesto medio è $\phi + s + d(n-1)/2$ con
  la compattazione e $\phi + r + d(g-1)/2$ con la ripartenza. A fissare il
  costo è la frequenza del taglio, nell'ipotesi di $r$ costante, che
  l'elenco letto per intero e il registro che cresce violano. Quale strategia
  regga dipende dal modello {cite}`rajasekaran2026harness`.
```

`````
